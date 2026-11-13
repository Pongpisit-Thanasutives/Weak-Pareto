"""Forward checks must propagate the same operator and classify the same fit."""
import csv
from pathlib import Path

import numpy as np
import pytest

from fpde_derivatives import spectral_space_derivative
from reproduce.make_forward import _multiplier, _simulate


@pytest.mark.parametrize("kind", ["riesz", "spectral_directional"])
@pytest.mark.parametrize("nx", [15, 16])
def test_periodic_forward_symbol_matches_real_grid_derivative(kind, nx):
    field = np.random.default_rng(7).normal(size=nx)
    k = 2 * np.pi * np.fft.fftfreq(nx, d=0.5)
    for beta in (0, 0.001, 1, 1.65, 2):
        m = _multiplier(k, beta, kind)
        expected = spectral_space_derivative(field[None, :], beta, nx * 0.5, riesz=(kind == "riesz"))
        np.testing.assert_allclose(np.fft.ifft(m * np.fft.fft(field)), expected[0], atol=2e-14)
        assert m[0] == (1 if beta == 0 else 0)


@pytest.mark.parametrize("kind", ["riemann_liouville", "caputo", "integer", None])
def test_finite_domain_operators_are_not_silently_propagated_as_periodic(kind):
    with pytest.raises(NotImplementedError, match="periodic symbol"):
        _multiplier(np.fft.fftfreq(8), 0.5, kind)


@pytest.mark.parametrize("alpha", [1.0, 0.82, 0.9999999])
def test_directional_first_derivative_preserves_even_grid_nyquist(alpha):
    x = np.arange(16, dtype=float)
    t = np.linspace(0, 0.5, 4)
    field = (-1.0) ** x
    trajectory = _simulate(field, t, x, alpha, [(0, 1.0, 1.0)], "spectral_directional")
    np.testing.assert_allclose(trajectory, np.repeat(field[None, :], len(t), axis=0), atol=1e-14)


def test_forward_archive_distinguishes_recovery_flags_and_reference_seed():
    main = Path(__file__).resolve().parents[1] / "reproduce/reference_results/branch_aware_campaign/main"
    with (main / "table_forward.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with (main / "table_equations.csv").open(newline="") as f:
        equations = {(r["benchmark"], r["noise"], r["seed"]): r["recovered"] for r in csv.DictReader(f)}
    assert len(rows) == len(equations) == 8
    for row in rows:
        assert row["reference_seed"] == "0"
        assert row["support_power_recovered"] == "yes"
        assert row["operator_recovered"] == equations[row["benchmark"], row["noise"], row["seed"]]
    assert sum(row["operator_recovered"] == "no" for row in rows) == 2


def test_subunit_order_near_one_uses_l1_instead_of_integer_exponential():
    from scipy.special import gamma

    x = np.arange(8, dtype=float) * (2 * np.pi / 8)
    field = np.cos(x)
    alpha = 1.0 - 1e-7
    t = np.array([0.0, 0.5])
    trajectory = _simulate(field, t, x, alpha, [(0, 2.0, 1.0)], "riesz")
    l1_factor = 1 / (1 + 0.5 ** alpha * gamma(2 - alpha))
    np.testing.assert_allclose(trajectory[1], field * l1_factor, atol=1e-14)


def test_representative_error_ties_use_smallest_coefficient_error(monkeypatch):
    from reproduce import make_equations

    errors = [(0.1, 0.4), (0.2, 0.8), (0.2, 0.05), (0.2, 0.7), (0.3, 0.01)]
    def run_mock(name, noise, seed, fast, overrides):
        return {"selected": {"seed": seed}}, None

    def matched_mock(name, selected, truth):
        eb, ex = errors[selected["seed"]]
        return {"e_beta_max": eb, "e_xi_max": ex}

    monkeypatch.setattr(make_equations, "run_weak", run_mock)
    monkeypatch.setattr(make_equations, "matched_errors", matched_mock)
    representative = make_equations.representative_model("test", 0, list(range(5)), False, None)
    assert representative[0] == 2
