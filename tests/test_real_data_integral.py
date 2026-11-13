import numpy as np
from scipy.special import gamma

from real_data.frozen_soil_creep_weak import fractional_integral_piecewise_constant


def test_fractional_integral_of_constant_matches_closed_form():
    alpha = 0.63
    t = np.linspace(0.0, 2.0, 101)
    h = t[1] - t[0]
    numerical = fractional_integral_piecewise_constant(np.ones_like(t), h, alpha)
    exact = t**alpha / gamma(alpha + 1.0)
    np.testing.assert_allclose(numerical, exact, rtol=2e-13, atol=2e-13)


def test_kelvin_fit_uses_change_from_a_nonzero_initial_strain():
    from real_data.frozen_soil_creep_weak import fit_at_order

    t = np.linspace(0.0, 3.0, 60)
    alpha = 0.63
    eps = 0.27 + 0.8*t**alpha
    fitted = fit_at_order(t, eps, alpha)
    np.testing.assert_allclose(fitted["fitted"], eps, atol=1e-13)
    np.testing.assert_allclose(fitted["c0"], 0.8*gamma(1 + alpha), atol=1e-13)
    assert abs(fitted["c1"]) < 1e-13


def test_creep_cli_records_custom_quadrature_grid(tmp_path, monkeypatch):
    import json
    import sys
    from scipy.io import savemat
    from real_data.frozen_soil_creep_weak import main

    t = np.linspace(0.1, 4.0, 10)
    for filename in ("creep.mat", "silt.mat"):
        savemat(tmp_path / filename, {"t": t, "ex": 1 - np.exp(-t)})
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["frozen_soil_creep_weak", "--data-dir", str(tmp_path),
                                     "--outdir", str(out), "--n-grid", "31"])
    main()
    meta = json.loads((out / "manifest.json").read_text())
    assert "31-point" in meta["quadrature"]
    assert json.loads((out / "clay.json").read_text())["n_quadrature_grid"] == 31
