#!/usr/bin/env python3
"""Support-conditioned local spatial-order identifiability diagnostic.

This script accompanies the optional manuscript subsection on local order
identifiability.  It does two things on the four main benchmarks:

1. It computes a dimensionless weak-design sensitivity

       S_beta = ||(I-P_Theta) d theta_beta / d beta||_2 / ||theta_beta||_2,

   on the clean field, true support, true temporal order, and exact (non-
   interpolated) weak features.  P_Theta is the orthogonal projector onto the
   complete true-support weak design.  S_beta measures the part of an order
   perturbation that cannot be reproduced, to first order, by refitting the
   coefficients of the fixed support.

2. It performs an oracle fixed-support profile experiment.  The true support,
   true temporal order/branch, and all other spatial orders are fixed; only the
   principal noninteger linear spatial order is varied.  At each trial order,
   all coefficients are refit on the same training rows using the paper's
   column-normalised ridge fit and scored by the same variance-normalised
   validation MSE.  The profile uses exact weak features, so it does not inherit
   order-grid interpolation error.

This is a post-hoc identifiability diagnostic, not part of Weak-Pareto model
selection and not a pre-discovery predictor.

Run from the Supplementary_Code root:

    PYTHONPATH=. python reproduce/run_local_order_identifiability.py

Outputs (under results/order_identifiability by default):
    sensitivity.csv
    fixed_support_per_seed.csv
    fixed_support_summary.csv
    profile_grid.csv
    table_local_order_identifiability.tex
    self_check.json
    environment.json
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import platform
from pathlib import Path
from typing import Sequence

from reproduce._revision_io import check_output

import numpy as np
import scipy
from scipy.optimize import minimize_scalar

from dataset_configs import load_benchmark, with_uniform_order_grids
from pareto_fde_discovery import train_val_split
from temporal_modes import infer_alpha_mode
from weak_pareto_fde_discovery import WeakFractionalFeatureBank


BENCHMARKS = (
    ("FADE", "paper_FADE_tsfade_fft"),
    ("Frac. RD (space)", "synthetic_space_fractional_RD"),
    ("Frac. RD (time-space)", "synthetic_time_space_fractional_RD"),
    ("Fractional Burgers", "synthetic_fractional_burgers"),
)


def _paper_config(name: str, noise: float, seed: int):
    data, cfg, truth = load_benchmark(name, profile="paper", seed=int(seed))
    cfg = dataclasses.replace(
        cfg,
        noise_percent=float(noise),
        seed=int(seed),
        progress=False,
        progress_de=False,
        exact_order_refit=True,
        exact_order_polish=True,
    )
    cfg = with_uniform_order_grids(cfg)
    return data, cfg, truth


def _principal_fractional_linear_term(expected_terms: Sequence[tuple[int, float]]) -> int:
    candidates = [
        (i, float(beta))
        for i, (p, beta) in enumerate(expected_terms)
        if int(p) == 0 and float(beta) > 0.0 and abs(float(beta) - round(float(beta))) > 1e-10
    ]
    if not candidates:
        raise RuntimeError(f"no positive noninteger linear spatial term in {expected_terms!r}")
    return max(candidates, key=lambda item: item[1])[0]


def _build_bank(name: str, noise: float, seed: int, *, measurement_seed: int | None = None) -> tuple[WeakFractionalFeatureBank, object, object]:
    data, cfg, truth = _paper_config(name, noise, seed)
    bank = WeakFractionalFeatureBank(data, cfg, test_budget="paper", measurement_seed=measurement_seed)
    bank.precompute(verbose=False)
    return bank, cfg, truth


def _true_structure(truth) -> tuple[float, str, list[int], list[float], int]:
    alpha = float(truth.expected_alpha)
    alpha_mode = infer_alpha_mode(alpha)
    terms = list(truth.expected_terms)
    powers = [int(p) for p, _ in terms]
    betas = [float(beta) for _, beta in terms]
    j = _principal_fractional_linear_term(terms)
    return alpha, alpha_mode, powers, betas, j


def _orthogonal_projector_action(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return P_X v using an SVD rank decision."""
    U, singular, _ = np.linalg.svd(np.asarray(X, dtype=float), full_matrices=False)
    if singular.size == 0 or singular[0] == 0.0:
        return np.zeros_like(v, dtype=float)
    tol = max(X.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.sum(singular > tol))
    if rank == 0:
        return np.zeros_like(v, dtype=float)
    Q = U[:, :rank]
    return Q @ (Q.T @ v)


def weak_design_sensitivity(name: str, *, step: float = 1e-4) -> dict[str, float | int | str]:
    bank, cfg, truth = _build_bank(name, 0.0, 0)
    alpha, alpha_mode, powers, betas, j = _true_structure(truth)
    X = bank.library_exact(alpha, powers, betas, alpha_mode=alpha_mode)
    theta = X[:, j]

    plus = list(betas)
    minus = list(betas)
    plus[j] += float(step)
    minus[j] -= float(step)
    theta_plus = bank.library_exact(alpha, powers, plus, alpha_mode=alpha_mode)[:, j]
    theta_minus = bank.library_exact(alpha, powers, minus, alpha_mode=alpha_mode)[:, j]
    dtheta = (theta_plus - theta_minus) / (2.0 * float(step))
    dtheta_perp = dtheta - _orthogonal_projector_action(X, dtheta)
    sensitivity = float(np.linalg.norm(dtheta_perp) / (np.linalg.norm(theta) + 1e-30))

    Xn = X / np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-30)
    operator = "Riesz" if bool(cfg.spectral_riesz) else "directional"

    # Closed-form single-term spectral sensitivity from the Fourier specialization
    # in the manuscript draft.  This is not substituted for the actual weak
    # sensitivity above; it is retained as a mechanism check.
    kappa = 2.0 * np.pi * np.fft.fftfreq(bank.data.x.size, d=float(bank.data.x[1] - bank.data.x[0]))
    nz = kappa != 0.0
    # The directional phase term assumes conjugate pairs. On an even grid
    # the single Nyquist coefficient is real and is not such a pair.
    if operator == "directional" and kappa.size % 2 == 0:
        nz[kappa.size // 2] = False
    k = kappa[nz]
    uhat = np.fft.fft(np.asarray(bank.data.U, dtype=float), axis=1)[:, nz]
    q = (np.abs(k)[None, :] ** (2.0 * float(betas[j]))) * (np.abs(uhat) ** 2)
    logk = np.log(np.abs(k))[None, :]
    qsum = float(np.sum(q))
    mean_log = float(np.sum(q * logk) / qsum)
    var_log = float(np.sum(q * (logk - mean_log) ** 2) / qsum)
    c_op = 0.0 if bool(cfg.spectral_riesz) else float(np.pi**2 / 4.0)
    spectral_sensitivity = float(np.sqrt(var_log + c_op))

    return {
        "benchmark": {dataset: label for label, dataset in BENCHMARKS}.get(name, name),
        "dataset": name,
        "operator": operator,
        "beta_true": float(betas[j]),
        "term_index": int(j),
        "n_weak_rows": int(bank.n_points),
        "finite_difference_step": float(step),
        "sensitivity": sensitivity,
        "sensitivity_squared": float(sensitivity**2),
        "normalized_design_condition_number": float(np.linalg.cond(Xn)),
        "single_term_spectral_variance": var_log,
        "single_term_operator_phase_constant": c_op,
        "single_term_spectral_sensitivity": spectral_sensitivity,
    }


def _fit_ridge(X: np.ndarray, y: np.ndarray, rows: np.ndarray, ridge: float) -> np.ndarray:
    Xr = np.asarray(X[rows], dtype=float)
    yr = np.asarray(y[rows], dtype=float)
    scales = np.linalg.norm(Xr, axis=0)
    scales[scales < 1e-14] = 1.0
    Xn = Xr / scales[None, :]
    coef_n = np.linalg.solve(Xn.T @ Xn + float(ridge) * np.eye(Xn.shape[1]), Xn.T @ yr)
    return coef_n / scales


def _val_rel_mse(X: np.ndarray, y: np.ndarray, coef: np.ndarray, rows: np.ndarray) -> float:
    yr = y[rows]
    resid = yr - X[rows] @ coef
    return float(np.mean(resid**2) / (np.var(yr) + 1e-14))


def fixed_support_profile(
    label: str,
    name: str,
    noise: float,
    seed: int,
    *,
    grid_points: int = 61,
    measurement_seed: int | None = None,
) -> tuple[dict[str, float | int | str], list[dict[str, float | int | str]]]:
    bank, cfg, truth = _build_bank(name, float(noise), int(seed), measurement_seed=measurement_seed)
    alpha, alpha_mode, powers, betas, j = _true_structure(truth)
    y = bank.target_exact(alpha, alpha_mode=alpha_mode)
    train_idx, val_idx = train_val_split(bank.n_points, cfg.val_fraction, cfg.seed)

    fixed_columns: dict[int, np.ndarray] = {}
    for k in range(len(powers)):
        if k != j:
            fixed_columns[k] = bank.library_exact(
                alpha, [powers[k]], [betas[k]], alpha_mode=alpha_mode
            )[:, 0]

    positive = np.asarray(cfg.beta_grid, dtype=float)
    positive = positive[positive > 1e-10]
    lo, hi = float(positive.min()), float(positive.max())

    def evaluate(beta: float) -> float:
        cols = []
        for k in range(len(powers)):
            if k == j:
                col = bank.library_exact(
                    alpha, [powers[k]], [float(beta)], alpha_mode=alpha_mode
                )[:, 0]
            else:
                col = fixed_columns[k]
            cols.append(col)
        X = np.column_stack(cols)
        coef = _fit_ridge(X, y, train_idx, float(cfg.ridge))
        return _val_rel_mse(X, y, coef, val_idx)

    grid = np.linspace(lo, hi, int(grid_points))
    grid = np.unique(np.concatenate([grid, np.asarray([betas[j]], dtype=float)]))
    values = np.asarray([evaluate(float(beta)) for beta in grid], dtype=float)
    i_best = int(np.argmin(values))
    beta_hat = float(grid[i_best])
    val_best = float(values[i_best])

    # Refine only inside the grid interval surrounding the best coarse point.
    if 0 < i_best < len(grid) - 1:
        left, right = float(grid[i_best - 1]), float(grid[i_best + 1])
        res = minimize_scalar(
            evaluate,
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-5, "maxiter": 100},
        )
        if bool(res.success) and float(res.fun) < val_best:
            beta_hat = float(res.x)
            val_best = float(res.fun)

    profile_rows = [
        {
            "benchmark": label,
            "dataset": name,
            "noise_percent": float(noise),
            "seed": int(seed),
            "beta": float(beta),
            "beta_true": float(betas[j]),
            "val_rel_mse": float(value),
        }
        for beta, value in zip(grid, values)
    ]
    result = {
        "benchmark": label,
        "dataset": name,
        "noise_percent": float(noise),
        "seed": int(seed),
        "beta_true": float(betas[j]),
        "beta_hat": beta_hat,
        "abs_beta_error": float(abs(beta_hat - betas[j])),
        "val_rel_mse": val_best,
        "alpha_fixed": alpha,
        "alpha_mode_fixed": alpha_mode,
        "support_size_fixed": int(len(powers)),
    }
    return result, profile_rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_main_table_tex(path: Path, summary: list[dict]) -> None:
    r"""Write the manuscript Table~\ref{tab:local-identifiability} body rows."""
    by_key = {(str(r["benchmark"]), float(r["noise_percent"])): r for r in summary}
    display = {
        "FADE": "FADE",
        "Frac. RD (space)": r"Frac.\ RD (space)",
        "Frac. RD (time-space)": r"Frac.\ RD (time--space)",
        "Fractional Burgers": r"Frac.\ Burgers",
    }
    order = ["FADE", "Frac. RD (space)", "Frac. RD (time-space)", "Fractional Burgers"]
    lines = []
    for label in order:
        r0 = by_key[(label, 0.0)]
        r10 = by_key[(label, 10.0)]
        s_beta = float(r0["sensitivity"])
        e0 = float(r0["mean_abs_beta_error"]); sd0 = float(r0["sample_sd_abs_beta_error"])
        e10 = float(r10["mean_abs_beta_error"]); sd10 = float(r10["sample_sd_abs_beta_error"])
        if label == "Fractional Burgers":
            clean = rf"$({e0/1e-5:.1f}\pm{sd0/1e-5:.1f}){{\times}}10^{{-5}}$"
        else:
            clean = rf"${e0:.4f}\pm{sd0:.4f}$"
        lines.append(
            f"{display[label]} & {r0['operator']} & ${s_beta:.3f}$ & {clean} & "
            rf"${e10:.4f}\pm{sd10:.4f}$ \\"
        )
    path.write_text("\n".join(lines) + "\n")


def self_check(step: float = 1e-4) -> dict:
    checks = []
    for label, name in BENCHMARKS:
        bank, _, truth = _build_bank(name, 0.0, 0)
        alpha, alpha_mode, powers, betas, j = _true_structure(truth)
        X = bank.library_exact(alpha, powers, betas, alpha_mode=alpha_mode)
        theta = X[:, j]

        plus = list(betas); minus = list(betas)
        plus[j] += step; minus[j] -= step
        dtheta = (
            bank.library_exact(alpha, powers, plus, alpha_mode=alpha_mode)[:, j]
            - bank.library_exact(alpha, powers, minus, alpha_mode=alpha_mode)[:, j]
        ) / (2.0 * step)
        perp = dtheta - _orthogonal_projector_action(X, dtheta)
        S = float(np.linalg.norm(perp) / (np.linalg.norm(theta) + 1e-30))

        half = step / 2.0
        plus2 = list(betas); minus2 = list(betas)
        plus2[j] += half; minus2[j] -= half
        dtheta2 = (
            bank.library_exact(alpha, powers, plus2, alpha_mode=alpha_mode)[:, j]
            - bank.library_exact(alpha, powers, minus2, alpha_mode=alpha_mode)[:, j]
        ) / (2.0 * half)
        perp2 = dtheta2 - _orthogonal_projector_action(X, dtheta2)
        S2 = float(np.linalg.norm(perp2) / (np.linalg.norm(theta) + 1e-30))

        # Deterministic first-order variable-projection identity.  Use a synthetic
        # mean exactly on the fixed-support model manifold so discretisation error
        # in the benchmark target cannot contaminate the check.
        nominal_coef = np.ones(X.shape[1], dtype=float)
        mu = X @ nominal_coef
        delta = 2e-4
        moved = list(betas); moved[j] += delta
        Xd = bank.library_exact(alpha, powers, moved, alpha_mode=alpha_mode)
        coef_d, *_ = np.linalg.lstsq(Xd, mu, rcond=None)
        observed_slope = float(np.linalg.norm(mu - Xd @ coef_d) / abs(delta))
        predicted_slope = float(np.linalg.norm(perp))
        ratio = observed_slope / (predicted_slope + 1e-30)

        checks.append({
            "benchmark": label,
            "sensitivity_step": S,
            "sensitivity_half_step": S2,
            "relative_step_difference": float(abs(S2 - S) / (abs(S2) + 1e-30)),
            "projection_identity_ratio": ratio,
        })
    passed = all(
        c["relative_step_difference"] < 1e-5 and abs(c["projection_identity_ratio"] - 1.0) < 5e-4
        for c in checks
    )
    return {"passed": bool(passed), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/order_identifiability")
    parser.add_argument("--noise", nargs="+", type=float, default=[0.0, 2.0, 5.0, 10.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--grid-points", type=int, default=61)
    parser.add_argument("--step", type=float, default=1e-4)
    parser.add_argument("--fast", action="store_true", help="quick two-seed 0/10%% software check")
    args = parser.parse_args()
    if args.fast:
        args.noise = [0.0, 10.0]
        args.seeds = [0, 1]
        args.grid_points = min(int(args.grid_points), 31)

    out = Path(args.out)
    check_output(out)
    out.mkdir(parents=True, exist_ok=True)

    sensitivity_rows = [weak_design_sensitivity(name, step=args.step) for _, name in BENCHMARKS]
    sensitivity_by_name = {str(r["dataset"]): r for r in sensitivity_rows}
    _write_csv(out / "sensitivity.csv", sensitivity_rows)

    per_seed: list[dict[str, float | int | str]] = []
    profile_rows: list[dict[str, float | int | str]] = []
    for label, name in BENCHMARKS:
        S = float(sensitivity_by_name[name]["sensitivity"])
        for noise in args.noise:
            errors = []
            for seed in args.seeds:
                rec, grid = fixed_support_profile(
                    label, name, float(noise), int(seed), grid_points=int(args.grid_points)
                )
                rec["sensitivity"] = S
                rec["operator"] = str(sensitivity_by_name[name]["operator"])
                per_seed.append(rec)
                profile_rows.extend(grid)
                errors.append(float(rec["abs_beta_error"]))
            print(
                f"{label:24s} noise={noise:>4g}%  S_beta={S:.4f}  "
                f"e_beta={np.mean(errors):.4f} +/- {np.std(errors, ddof=1):.4f}"
            )

    _write_csv(out / "fixed_support_per_seed.csv", per_seed)
    _write_csv(out / "profile_grid.csv", profile_rows)

    # summary without relying on any paper table or hard-coded result
    summary = []
    for label, name in BENCHMARKS:
        sens = sensitivity_by_name[name]
        for noise in args.noise:
            sub = [r for r in per_seed if r["dataset"] == name and float(r["noise_percent"]) == float(noise)]
            errs = np.asarray([float(r["abs_beta_error"]) for r in sub], dtype=float)
            summary.append({
                "benchmark": label,
                "operator": str(sens["operator"]),
                "sensitivity": float(sens["sensitivity"]),
                "noise_percent": float(noise),
                "n_seeds": int(len(errs)),
                "mean_abs_beta_error": float(np.mean(errs)),
                "sample_sd_abs_beta_error": float(np.std(errs, ddof=1)) if len(errs) > 1 else 0.0,
            })
    _write_csv(out / "fixed_support_summary.csv", summary)
    if {float(v) for v in args.noise} >= {0.0, 10.0}:
        _write_main_table_tex(out / "table_local_order_identifiability.tex", summary)

    check = self_check(step=float(args.step))
    with (out / "self_check.json").open("w") as handle:
        json.dump(check, handle, indent=2)
    if not check["passed"]:
        raise RuntimeError("local-order identifiability self-check failed")

    env = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "noise_levels": [float(v) for v in args.noise],
        "seeds": [int(v) for v in args.seeds],
        "grid_points": int(args.grid_points),
        "finite_difference_step": float(args.step),
    }
    with (out / "environment.json").open("w") as handle:
        json.dump(env, handle, indent=2)

    print("self-check: PASS")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
