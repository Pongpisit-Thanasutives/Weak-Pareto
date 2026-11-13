from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fractional_weak_form import integer_time_derivative_matrix

from two_dimensional import run_2d_experiments as runner
from two_dimensional import weak_pareto_2d as wp2


ROOT = Path(__file__).resolve().parents[1]
TWOD = ROOT / "two_dimensional"


def test_tensor_contraction_matches_einsum():
    rng = np.random.default_rng(3)
    U = rng.normal(size=(5, 6, 7))
    A = rng.normal(size=(2, 5))
    B = rng.normal(size=(3, 6))
    C = rng.normal(size=(4, 7))
    scale = 0.17
    got = wp2.contract(U, A, B, C, scale).reshape(2, 3, 4)
    expected = scale * np.einsum("txy,at,bx,cy->abc", U, A, B, C)
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-13)


def test_directional_discrete_adjoint_identity():
    rng = np.random.default_rng(5)
    n = 48
    x = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    k = 2 * np.pi * np.fft.fftfreq(n, d=x[1] - x[0])
    u = rng.normal(size=n)
    tests = rng.normal(size=(4, n))
    beta = 1.37
    multiplier = np.zeros(n, dtype=complex)
    nz = k != 0
    multiplier[nz] = np.abs(k[nz]) ** beta * np.exp(
        0.5j * np.pi * beta * np.sign(k[nz])
    )
    Xu = np.fft.ifft(np.fft.fft(u) * multiplier).real
    adjoint_tests = wp2.conj_multiplier_adjoint(tests, k, beta)
    np.testing.assert_allclose(tests @ Xu, adjoint_tests @ u, rtol=1e-12, atol=1e-11)


@pytest.mark.parametrize("alpha", [0.83, 0.998, 1.0, 1.002, 1.19])
def test_gram_objective_equals_explicit_interpolated_objective(alpha):
    with np.load(TWOD / "data" / "benchmark_A.npz") as archive:
        t, x, y, U = (archive[key] for key in ("t", "x", "y", "U"))
    lib = wp2.Library2D(
        U, t, x, y,
        np.linspace(0.55, 1.25, 9),
        np.linspace(0.5, 2.5, 11),
        Kt=5, Kx=6, Ky=6,
        spatial_width=0.08,
    )
    rng = np.random.default_rng(7)
    idx = rng.permutation(lib.K)
    va, tr = idx[: lib.K // 4], idx[lib.K // 4 :]
    lib.set_split(tr, va)
    terms = [("x", 0, 1.67), ("y", 0, 1.43)]
    _, xi_gram, eval_gram = wp2.objective(lib, alpha, terms, tr, va)

    columns = np.stack([lib.column(direction, beta) for direction, _, beta in terms], axis=1)
    target = lib.target(alpha)
    xi_explicit = wp2.ridge_fit(columns[tr], target[tr])
    residual = target[va] - columns[va] @ xi_explicit
    eval_explicit = np.mean(residual**2) / (np.var(target[va]) + wp2.EPS)
    np.testing.assert_allclose(xi_gram, xi_explicit, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(eval_gram, eval_explicit, rtol=1e-10, atol=1e-12)


def _small_branch_library():
    t = np.linspace(0.0, 1.0, 14)
    x = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
    y = np.linspace(0.0, 2 * np.pi, 10, endpoint=False)
    U = (1 + t[:, None, None]**2) * (
        np.cos(x)[None, :, None] + np.sin(y)[None, None, :]
    )
    return wp2.Library2D(U, t, x, y, np.linspace(.55, 1.25, 9),
                        np.linspace(.5, 2.5, 9), Kt=4, Kx=4, Ky=4,
                        spatial_width=.08)


def test_temporal_interpolation_never_blends_branches():
    lib = _small_branch_library()
    for alpha in (.55, .998, 1., 1.002, 1.25):
        i, j, w0, w1 = lib._alpha_wts(alpha)
        assert wp2.infer_alpha_mode(lib.alpha_grid[i]) == wp2.infer_alpha_mode(alpha)
        assert wp2.infer_alpha_mode(lib.alpha_grid[j]) == wp2.infer_alpha_mode(alpha)
        np.testing.assert_allclose(lib.target(alpha), w0 * lib.B[i] + w1 * lib.B[j])
    for alpha in (.9995, 1.0005):
        with pytest.raises(ValueError, match="outside the admissible"):
            lib.target(alpha)


def test_exact_integer_target_uses_integer_difference_matrix():
    lib = _small_branch_library()
    D = integer_time_derivative_matrix(lib.t.size, lib.t[1] - lib.t[0])
    expected = wp2.contract(lib.U, (D.T @ lib.Th.T).T, lib.Px, lib.Py, lib.scale)
    np.testing.assert_allclose(lib.target(1.0), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(lib.target(1.0), lib.exact_target(1.0))


def test_search_and_exact_polish_preserve_integer_branch():
    lib = _small_branch_library()
    # Restrict only this unit test to integer time so DE and exact polish must
    # optimize spatial orders without perturbing alpha off its singleton branch.
    lib.alpha_modes = ("integer",)
    idx = np.arange(lib.K)
    va, tr = idx[::4], np.delete(idx, idx[::4])
    lib.set_split(tr, va)
    model = wp2.best_model_of_size(lib, 1, tr, va, (.55, 1.25), (.5, 2.5),
                                  maxiter=1, popsize=3)
    assert model["alpha"] == 1.0
    result = wp2.polish_and_refit(lib, model, tr, va, (.55, 1.25), (.5, 2.5), maxiter=5)
    assert result["alpha"] == 1.0
    assert result["alpha_mode"] == "integer"
    columns = np.column_stack([lib.exact_column(d, b) for d, _, b in result["terms"]])
    expected = wp2.ridge_fit(columns, lib.exact_target(1.0))
    np.testing.assert_allclose(result["xi"], expected)


def test_every_direction_pattern_searches_all_temporal_modes(monkeypatch):
    from types import SimpleNamespace

    lib = _small_branch_library()
    idx = np.arange(lib.K)
    va, tr = idx[::4], np.delete(idx, idx[::4])
    lib.set_split(tr, va)
    searched_bounds = []

    def evaluate_midpoint(fun, bounds, **kwargs):
        searched_bounds.append(bounds)
        x = np.mean(bounds, axis=1)
        return SimpleNamespace(x=x, fun=fun(x))

    monkeypatch.setattr(wp2, "differential_evolution", evaluate_midpoint)
    wp2.best_model_of_size(lib, 1, tr, va, (.55, 1.25), (.5, 2.5))
    assert len(searched_bounds) == 6  # x/y patterns times three temporal modes
    for group in (searched_bounds[:3], searched_bounds[3:]):
        assert group[0][0] == (.55, .999)
        assert group[1] == [(.5, 2.5)]  # integer alpha is fixed, not optimized
        assert group[2][0] == (1.001, 1.25)


def test_matching_is_optimal_within_direction():
    model = {
        "alpha": 0.85,
        "terms": [("x", 0, 1.65), ("x", 0, 1.02), ("y", 0, 1.41)],
        "xi": [0.31, -0.59, 0.19],
    }
    score = runner.match_and_score(model, runner.TRUTH["B"])
    assert score is not None
    assert score["e_beta_max"] < 0.06
    assert score["e_xi_max"] < 0.06


def test_reference_manifest_and_fields_are_consistent():
    manifest = json.loads((TWOD / "data" / "generation_manifest.json").read_text())
    assert set(manifest) == {"A", "B"}
    for benchmark in ("A", "B"):
        with np.load(TWOD / "data" / f"benchmark_{benchmark}.npz") as archive:
            assert archive["U"].shape == (90, 80, 80)
            assert np.isfinite(archive["U"]).all()
        assert manifest[benchmark]["nt"] == 90
        assert manifest[benchmark]["ng"] == 80
        assert manifest[benchmark]["l1_relative_residual"] < 0.01


def test_paper_rule_gives_reported_weak_row_count():
    kt, kx = wp2.paper_test_counts(90, 80)
    _, ky = wp2.paper_test_counts(90, 80)
    assert (kt, kx, ky) == (30, 40, 40)
    assert kt * kx * ky == 48_000


def test_reported_reference_archive_is_complete():
    records = runner.load_records(TWOD / "reference_results")
    assert len(records) == 70
    main = [row for row in records if row["experiment"] in {"A", "B"}]
    assert len(main) == 50
    assert all(row["support_recovered"] for row in main)
    assert all(row["operator_recovered"] for row in main)


def test_refined_grid_reference_archive_is_complete():
    records = runner.load_records(TWOD / "resolution_112" / "results")
    assert len(records) == 25
    assert {row["weak_rows"] for row in records} == {94_080}
    assert all(row["operator_recovered"] for row in records)


@pytest.mark.parametrize("archive", ["reference_results", "resolution_112/results"])
def test_corrected_archive_protocol_and_metrics(archive):
    for row in runner.load_records(TWOD / archive):
        assert row["temporal_search"] == "separate_branches_with_exact_integer"
        assert row["alpha_mode"] == wp2.infer_alpha_mode(row["alpha"])
        assert len(row["terms"]) == len(row["xi"]) == row["selected_support"]
        assert np.isfinite(row["xi"]).all()
        score = runner.match_and_score(row, runner.TRUTH[row["benchmark"]])
        assert row["support_recovered"] == (score is not None)
        if score is None:
            assert row["errors"] is None
            assert not row["operator_recovered"]
        else:
            for name, value in score.items():
                np.testing.assert_allclose(row["errors"][name], value, rtol=1e-13, atol=1e-14)
            assert row["operator_recovered"] == (
                row["alpha_mode"] == wp2.infer_alpha_mode(runner.TRUTH[row["benchmark"]]["alpha"])
                and score["e_alpha"] <= runner.ORDER_TOLERANCE
                and score["e_beta_max"] <= runner.ORDER_TOLERANCE
            )


@pytest.mark.parametrize("truth_alpha, fitted_alpha, recovered", [
    (0.99, 1.0, False),
    (1.0, 0.99, False),
    (1.01, 1.0, False),
    (0.99, 0.98, True),
    (1.0, 1.0, True),
    (1.01, 1.02, True),
])
def test_complete_recovery_requires_correct_temporal_branch(
    monkeypatch, truth_alpha, fitted_alpha, recovered,
):
    """A small order error does not make a different Caputo branch correct."""
    truth = {"alpha": truth_alpha, "terms": [("x", 1.7, 0.3)]}
    model = {
        "alpha": fitted_alpha,
        "alpha_mode": wp2.infer_alpha_mode(fitted_alpha),
        "terms": [("x", 0, 1.7)],
        "xi": [0.3],
    }
    monkeypatch.setattr(wp2, "discover", lambda *args, **kwargs: (model, [model], [0.0]))
    grid = np.arange(4, dtype=float)
    record = runner.one_run(
        np.ones((4, 4, 4)), grid, grid, grid, truth,
        rho=0.0, seed=0, cmax=1, width=None,
    )
    assert record["support_recovered"]
    assert record["errors"]["e_alpha"] < runner.ORDER_TOLERANCE
    assert record["operator_recovered"] is recovered


def test_paper_width_is_applied_on_full_periodic_length():
    with np.load(TWOD / "data" / "benchmark_A.npz") as archive:
        t, x, y, U = (archive[key] for key in ("t", "x", "y", "U"))
    kt, kx = wp2.paper_test_counts(t.size, x.size)
    _, expected = wp2.paper_widths(t, x, kx)
    L = (x[1] - x[0]) * x.size
    lib = wp2.Library2D(
        U, t, x, y, np.linspace(0.55, 1.25, 3), np.linspace(0.5, 2.5, 3),
        Kt=kt, Kx=kx, Ky=kx, spatial_width=expected / L,
    )
    assert np.isclose(lib.spatial_width_x, expected)
    assert np.isclose(lib.spatial_width_y, expected)


@pytest.mark.parametrize("archive", ["reference_results", "resolution_112/results"])
def test_reported_summary_values_match_per_run_archive(archive):
    import csv

    directory = TWOD / archive
    with (directory / "summary_2d.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    records = runner.load_records(directory)
    covered = 0
    for row in rows:
        width = None if row["width"] == "paper-rule" else float(row["width"])
        group = [r for r in records
                 if (r["experiment"], r["benchmark"], r["width"], r["noise"])
                 == (row["experiment"], row["benchmark"], width, float(row["noise"]))]
        covered += len(group)
        assert len(group) == int(row["n_seeds"])
        assert sum(r["support_recovered"] for r in group) == int(row["support_recovered"])
        assert sum(r["operator_recovered"] for r in group) == int(row["operator_recovered"])
        recovered = [r for r in group if r["support_recovered"]]
        for name in ("e_alpha", "e_beta_max", "e_xi_max"):
            values = [r["errors"][name] for r in recovered]
            expected = np.mean(values) if values else np.nan
            np.testing.assert_allclose(float(row[name + "_mean"]), expected,
                                       rtol=1e-12, atol=1e-14)
            expected_std = (np.std(values, ddof=1) if len(values) > 1
                            else 0.0 if values else np.nan)
            np.testing.assert_allclose(float(row[name + "_std"]), expected_std,
                                       rtol=1e-12, atol=1e-14)
    assert covered == len(records)
