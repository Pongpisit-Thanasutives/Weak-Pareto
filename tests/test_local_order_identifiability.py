from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from reproduce.run_local_order_identifiability import _orthogonal_projector_action


def test_profiled_first_order_projection_identity_synthetic() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(40, 3))
    dtheta = rng.normal(size=40)
    perp = dtheta - _orthogonal_projector_action(X, dtheta)

    # min_v ||X v + dtheta|| is the norm of the component orthogonal to col(X).
    v, *_ = np.linalg.lstsq(X, -dtheta, rcond=None)
    residual = X @ v + dtheta
    assert np.allclose(np.linalg.norm(residual), np.linalg.norm(perp), rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(X.T @ perp) < 1e-10


def test_archived_local_order_identifiability_results_are_complete() -> None:
    root = Path(__file__).resolve().parents[1] / "reproduce" / "reference_results" / "order_identifiability"
    with (root / "sensitivity.csv").open(newline="") as handle:
        sensitivity = list(csv.DictReader(handle))
    with (root / "fixed_support_summary.csv").open(newline="") as handle:
        summary = list(csv.DictReader(handle))
    check = json.loads((root / "self_check.json").read_text())

    assert check["passed"] is True
    assert len(sensitivity) == 4
    assert len(summary) == 16  # 4 benchmarks x 4 noise levels
    assert {float(r["noise_percent"]) for r in summary} == {0.0, 2.0, 5.0, 10.0}

    s = {r["benchmark"]: float(r["sensitivity"]) for r in sensitivity}
    assert s["Fractional Burgers"] > s["FADE"] > s["Frac. RD (space)"] > s["Frac. RD (time-space)"]

    e10 = {
        r["benchmark"]: float(r["mean_abs_beta_error"])
        for r in summary
        if float(r["noise_percent"]) == 10.0
    }
    assert e10["Fractional Burgers"] < e10["FADE"] < e10["Frac. RD (space)"] < e10["Frac. RD (time-space)"]
