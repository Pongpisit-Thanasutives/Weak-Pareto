"""Checks of the controlled intervention and independent solution reference."""
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pytest
from scipy.special import gamma

from fpde_derivatives import caputo_l1_time
from reproduce.revision_excitation import (
    PROTOCOL, build_bank, field_hash, fixed_temporal_config, measurement_seed,
    mode_reference, propagate, refined_reference, richer_initial_condition, settings,
)


@pytest.mark.parametrize("system", ["space", "time_space"])
def test_new_generator_reproduces_original_when_initial_field_is_unchanged(system):
    original, *_ = settings(system, 1, 0, 2)
    recreated = propagate(original, original.U[0], system)
    np.testing.assert_allclose(recreated.U, original.U, rtol=2e-14, atol=2e-14)


@pytest.mark.parametrize("system", ["space", "time_space"])
def test_initial_intervention_preserves_scale_but_exposes_all_eight_modes(system):
    fields = []
    for seed in (0, 7):
        original, *_ = settings(system, 1, 0, seed)
        rich = richer_initial_condition(original)
        np.testing.assert_array_equal(rich, richer_initial_condition(original))
        assert rich.mean() == pytest.approx(original.U[0].mean(), abs=1e-15)
        assert np.linalg.norm(rich-rich.mean()) == pytest.approx(
            np.linalg.norm(original.U[0]-original.U[0].mean()), rel=1e-14)
        modes = abs(np.fft.rfft(rich))
        assert min(modes[1:9]) > .3*max(modes[1:9])
        assert max(modes[9:]) < .04*min(modes[1:9])
        fields.append(rich)
    assert not np.array_equal(*fields)  # Initial perturbations are still seed-specific.


def test_temporal_oracle_changes_only_the_temporal_search():
    data, cfg, truth, counts, widths = settings("time_space", 1, 5, 3)
    cfg_oracle = fixed_temporal_config(cfg, truth.expected_alpha)
    changed = {key for key in vars(cfg) if getattr(cfg, key) != getattr(cfg_oracle, key)}
    assert changed == {"alpha_grid"}
    broad = build_bank(data, cfg, counts, widths, measurement_seed=measurement_seed(3))
    oracle = build_bank(data, cfg_oracle, counts, widths, measurement_seed=measurement_seed(3))
    np.testing.assert_array_equal(broad.U, oracle.U)
    np.testing.assert_array_equal(broad.time_tests, oracle.time_tests)
    np.testing.assert_array_equal(broad.space_tests, oracle.space_tests)
    assert oracle.alpha_grid.tolist() == [.82]
    assert oracle.available_alpha_modes() == ("fractional_subunit",)


def test_time_space_fields_satisfy_discrete_equation_and_converge_to_independent_reference():
    original, *_ = settings("time_space", 1, 0, 0)
    u0 = richer_initial_condition(original)
    coarse = propagate(original, u0, "time_space")
    k = 2*np.pi*np.fft.fftfreq(len(original.x), original.dx)
    riesz = np.fft.ifft(-abs(k)**1.55*np.fft.fft(coarse.U, axis=1), axis=1).real
    lhs = caputo_l1_time(coarse.U, .82, coarse.dt)
    np.testing.assert_allclose(lhs[1:], (.03*coarse.U+.12*riesz)[1:], atol=2e-13, rtol=2e-11)
    t = np.linspace(original.t[0], original.t[-1], 2*len(original.t)-1)
    fine_template = replace(original, t=t, U=np.zeros((len(t), len(original.x))))
    fine = propagate(fine_template, u0, "time_space")
    reference = mode_reference(coarse, "time_space")
    refined = refined_reference(coarse, "time_space")
    np.testing.assert_allclose(reference, refined, atol=2e-12, rtol=2e-12)
    # The convergent defining series is safe for these small arguments, giving
    # a representation-independent check of the Laplace-density reference.
    modal_ratio = np.fft.fft(reference[-1])/np.fft.fft(u0)
    for mode in (1, 3, 8):
        z = (.03-.12*abs(k[mode])**1.55)*coarse.t[-1]**.82
        series = sum(z**j/gamma(1+.82*j) for j in range(100))
        assert modal_ratio[mode] == pytest.approx(series, abs=1e-12)
    error = np.linalg.norm(coarse.U-reference)
    fine_error = np.linalg.norm(fine.U[::2]-reference)
    assert fine_error < .6*error


def test_archived_excitation_inputs_pair_and_recount_recovery():
    root = Path(__file__).resolve().parents[1]/"reproduce"/"reference_results"/"revision_excitation"
    if not root.exists():
        pytest.skip("The excitation archive is not installed")
    protocol = json.loads((root/"protocol.json").read_text())
    assert protocol == PROTOCOL
    paths = list((root/"runs").glob("*.json"))
    assert len(paths) == 164
    summaries = json.loads((root/"summary.json").read_text())
    for summary in summaries:
        subset = [json.loads(path.read_text()) for path in paths
                  if path.stem.startswith(f"{summary['system']}_n{summary['noise']:g}_")
                  and path.stem.endswith("_"+summary["method"])]
        assert len(subset) == summary["n"]
        assert sum(r["metrics"]["support_power_ok"] for r in subset) == summary["support"]
        assert sum(r["metrics"]["operator_structure_ok"] for r in subset) == summary["complete"]
    for system in ("space", "time_space"):
        for seed in range(20):
            stem = f"{system}_s{seed:03}"
            metadata = json.loads((root/"fields"/(stem+".json")).read_text())
            with np.load(root/"fields"/(stem+".npz")) as fields:
                assert field_hash(fields["U"]) == metadata["clean_sha256"]
                assert field_hash(fields["reference_U"]) == metadata["reference_sha256"]
            for noise in (5, 10):
                a, b = [json.loads((root/"runs"/f"{system}_n{noise}_s{seed:03}_{method}.json").read_text())
                        for method in ("unrestricted", "oracle_time")]
                assert a["clean_sha256"] == b["clean_sha256"] == metadata["clean_sha256"]
                assert a["noisy_sha256"] == b["noisy_sha256"]
                assert a["measurement_seed"] == b["measurement_seed"] == measurement_seed(seed)
                with np.load(root/"fields"/f"{system}_n{noise}_s{seed:03}_observed.npz") as observed:
                    assert field_hash(observed["U"]) == a["noisy_sha256"]
                assert b["selected"]["alpha"] == (1. if system=="space" else .82)
