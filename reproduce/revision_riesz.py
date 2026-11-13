#!/usr/bin/env python3
"""Reproduce the historical shared-stream Riesz experiments with the 1D selector.

The primary independent-noise tables use revision_primary_riesz.py. This command
retains the original protocol for an explicit historical comparison.

From Supplementary_Code:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
        python reproduce/revision_riesz.py --workers 4 --out results/riesz

The 'horizon', 'family' and 'diagnostics' stages may also be run separately.
Use a fresh output folder to recompute all fits.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize_scalar
from scipy.special import gamma

from reproduce._repro_common import _config_for, matched_errors
from fpde_datasets import (
    add_multiplicative_uniform_noise,
    make_space_fractional_advection_dispersion,
    make_time_space_fractional_advection_dispersion,
)
from pareto_fde_discovery import train_val_split
from identity_ambiguity import compare_identity_alternative
from fractional_weak_form import EPS as WEAK_RESIDUAL_EPS
from reproduce.run_local_order_identifiability import _fit_ridge, _orthogonal_projector_action, _val_rel_mse
from reproduce._revision_io import (
    OUTPUT_ROOT, check_environment, check_values, output_directory, write_csv, write_json,
)
from weak_pareto_fde_discovery import (
    WeakFractionalFeatureBank,
    _base_weak_widths,
    _default_test_counts,
    build_best_subset_pareto_problem,
    run_best_subset_pareto_de,
)

SYSTEMS = {
    "space": "synthetic_space_fractional_RD",
    "time_space": "synthetic_time_space_fractional_RD",
}
DEFAULT_OUT = OUTPUT_ROOT / "riesz"


def json_value(value):
    """Represent unreported metrics as null and keep the output valid JSON."""
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(x) for x in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(path, value):
    write_json(path, json_value(value), indent=1)


def field_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def settings(system, factor, noise, seed):
    """Keep the short trajectory prefix, time step, test widths and centre spacing."""
    original, cfg, truth = _config_for(SYSTEMS[system], noise, seed, False, weak=True)
    data = original
    widths = _base_weak_widths(original, "paper")
    nt_test, nx_test = _default_test_counts(*original.U.shape, budget="paper")
    if factor != 1:
        generator = (make_space_fractional_advection_dispersion if system == "space"
                     else make_time_space_fractional_advection_dispersion)
        data = generator(nt=(len(original.t) - 1) * factor + 1, nx=len(original.x),
                         t_end=original.t[-1] * factor, seed=seed)
        np.testing.assert_allclose(data.U[:len(original.t)], original.U, atol=1e-11, rtol=1e-11)
        # Gaussian centres lie 2.5 temporal widths inside each endpoint.
        short_span = original.t[-1] - original.t[0] - 5 * widths[0]
        long_span = data.t[-1] - data.t[0] - 5 * widths[0]
        nt_test = round((nt_test - 1) * long_span / short_span) + 1
    return data, cfg, truth, (nt_test, nx_test), widths


def build_bank(data, cfg, counts, widths, family="riesz", *, measurement_seed=None):
    return WeakFractionalFeatureBank(
        data, cfg, test_budget="paper", test_counts=counts,
        time_width=widths[0], space_width=widths[1], space_kind=family, measurement_seed=measurement_seed,
    )


def fit_path(job):
    system, factor, noise, seed, out, _ = job
    return out / "runs" / f"{system}_x{factor}_n{noise:g}_s{seed:03}.json"


def record_bank(record, *, allow_platform_roundoff=False):
    """Reconstruct the saved noise stream and return bank plus validation metadata.

    If explicitly permitted, differing field bytes require an exact residual
    replay check (atol=1e-10, rtol=1e-8). This documents numerical compatibility,
    not bytewise field equality or a proven explanation of a hash difference.
    """
    data, cfg, _, counts, widths = settings(record["system"], record["factor"],
                                          record["noise"], record["seed"])
    expected = dict(grid=list(data.U.shape), horizon=float(data.t[-1]),
                    tests=list(counts), widths=list(widths), engine="explicit")
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Saved fit configuration differs from reconstructed settings")
    bank = build_bank(data, cfg, counts, widths, record["spatial_family"],
                      measurement_seed=record.get("measurement_seed"))
    hashes = dict(clean_sha256=field_hash(data.U), noisy_sha256=field_hash(bank.U))
    matches = all(record[k] == v for k, v in hashes.items())
    info = dict(bitwise_field_match=matches, regenerated_hashes=hashes,
                archived_hashes={k: record[k] for k in hashes})
    if not matches:
        if not allow_platform_roundoff:
            raise ValueError("Regenerated field hashes differ; explicitly permit numerical replay validation")
        model = record["selected"]
        y = bank.target_exact(model["alpha"], model["alpha_mode"])
        X = bank.library_exact(model["alpha"], model["p_tuple"], model["beta_tuple"], model["alpha_mode"])
        replay = float(np.linalg.norm(y-X@np.asarray(model["coefficients"]))
                       / (np.linalg.norm(y) + WEAK_RESIDUAL_EPS))
        archived = float(model["full_data_rel_l2"])
        if not np.isclose(replay, archived, atol=1e-10, rtol=1e-8):
            raise ValueError(f"Archived exact residual {archived:.12g} does not replay: {replay:.12g}")
        info.update(archived_exact_residual=archived, replayed_exact_residual=replay,
                    replay_atol=1e-10, replay_rtol=1e-8)
    return bank, info


def load_fit(job):
    system, factor, noise, seed, _, family = job
    path = fit_path(job)
    if not path.is_file():
        raise FileNotFoundError(f"Missing fitted model {path}. Run the horizon stage for these seeds first.")
    record = json.loads(path.read_text())
    expected = dict(system=system, factor=factor, noise=noise, seed=seed,
                    spatial_family=family, engine="explicit")
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Model record conflicts with its requested run: {path}")
    return record


def run_one(job, *, measurement_seed=None):
    system, factor, noise, seed, _, family = job
    path = fit_path(job)
    data, cfg, truth, counts, widths = settings(system, factor, noise, seed)
    if path.exists():
        previous = load_fit(job)
        noise_seed = seed if measurement_seed is None else measurement_seed
        noisy = add_multiplicative_uniform_noise(data.U, noise, noise_seed)
        expected = dict(grid=list(data.U.shape), horizon=float(data.t[-1]), tests=list(counts),
                        widths=list(widths), clean_sha256=field_hash(data.U), noisy_sha256=field_hash(noisy))
        expected["measurement_seed"] = measurement_seed
        if any(previous.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Cached fit inputs differ for {path}. Use a fresh output directory.")
        return
    bank = build_bank(data, cfg, counts, widths, family, measurement_seed=measurement_seed)
    bank.precompute(verbose=False)
    problem = build_best_subset_pareto_problem(bank, cfg)
    result = run_best_subset_pareto_de(
        problem, cfg, data=data, verbose=False, export_selected_fde=False,
    )
    model = result["selected"]
    metrics = matched_errors(SYSTEMS[system], model, truth)
    if family != "riesz":
        metrics["operator_structure_ok"] = False
    save_json(path, dict(
        **({"measurement_seed": measurement_seed} if measurement_seed is not None else {}),
        engine="explicit", spatial_family=family, system=system, factor=factor,
        horizon=float(data.t[-1]), noise=noise, seed=seed, grid=list(data.U.shape),
        tests=list(counts), widths=list(widths), clean_sha256=field_hash(data.U),
        noisy_sha256=field_hash(bank.U), selected=model, metrics=metrics,
        bounds=[float(cfg.alpha_grid[0]), float(cfg.alpha_grid[-1])],
        best_by_c=result["best_by_c"], pareto_sizes=list(map(int, result["pareto"])),
    ))
    print(f"{path.stem}: support={metrics['support_power_ok']}, complete={metrics['operator_structure_ok']}", flush=True)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denominator
    halfwidth = z * np.sqrt(p*(1-p)/n + z**2/(4*n*n)) / denominator
    return max(0., centre-halfwidth), min(1., centre+halfwidth)


def summarize(out, jobs):
    groups = {}
    for job in jobs:
        row = load_fit(job)
        key = row["system"], row["factor"], row["noise"]
        groups.setdefault(key, []).append(row)
    summary = []
    for (system, factor, noise), rows in sorted(groups.items()):
        n = len(rows)
        record = dict(system=system, factor=factor, horizon=rows[0]["horizon"], noise=noise, n=n)
        for key in ["support_power_ok", "operator_structure_ok", "alpha_mode_ok"]:
            record[key] = sum(r["metrics"][key] for r in rows)
            record[key+"_lo"], record[key+"_hi"] = wilson(record[key], n)
        matched = [r for r in rows if r["metrics"]["support_power_ok"]]
        for key in ["e_alpha", "e_beta_max", "e_xi_l2"]:
            errors = [r["metrics"][key] for r in matched]
            record[key+"_conditioned_mean"] = float(np.mean(errors)) if errors else None
        record["temporal_bound_hits"] = sum(
            min(abs(r["selected"]["alpha"]-v) for v in r["bounds"]) < 1.e-5 for r in rows
        )
        record["lower_temporal_bound_hits"] = sum(
            abs(r["selected"]["alpha"] - r["bounds"][0]) < 1.e-5 for r in rows
        )
        record["identity_selected"] = sum(
            any(p == 0 and abs(b) < 1.e-8 for p, b in zip(
                r["selected"]["p_tuple"], r["selected"]["beta_tuple"])) for r in rows
        )
        summary.append(record)
    write_csv(out / "summary.csv", summary)


def mode_reference(data, system):
    """Independent modal solution for either published Riesz equation."""
    k = 2*np.pi*np.fft.fftfreq(len(data.x), data.dx)
    if system == "space":
        amplitude = np.exp(data.t[:,None] * (.04 - .18*abs(k)**1.65))
    else:
        alpha = .82
        lam = .03 - .12*abs(k)**1.55
        amplitude = np.ones((len(data.t), len(k)))
        for j in np.flatnonzero(lam > 0):
            z = lam[j] * data.t**alpha
            amplitude[:, j] = sum(z**p / gamma(1 + alpha*p) for p in range(24))
        # Negative eigenvalues: positive Laplace-density representation of
        # E_alpha(-|lambda| t^alpha), integrated on a log-rate grid.
        q, weights = np.polynomial.legendre.leggauss(12)
        log_rates = (np.arange(-58, 39)[:, None] + .5*(1 + q)).ravel()
        g = np.exp(alpha*log_rates)
        density = (np.tile(.5*weights, 97) * np.sin(np.pi*alpha) / np.pi * g
                   / (g*g + 2*g*np.cos(np.pi*alpha) + 1))
        for j in np.flatnonzero(lam < 0):
            rates = (-lam[j])**(1/alpha) * np.exp(log_rates)
            amplitude[:, j] = np.exp(-data.t[:, None] * rates) @ density
        amplitude[0] = 1.
    return np.fft.ifft(amplitude * np.fft.fft(data.U[0])[None, :], axis=1).real


def design_geometry(data, cfg, truth, counts, widths):
    bank = build_bank(data, cfg, counts, widths)
    alpha = truth.expected_alpha
    beta = truth.expected_terms[1][1]
    step = 1.e-4
    design = bank.library_exact(alpha, [0, 0], [0, beta])
    right = bank.library_exact(alpha, [0], [beta + step])[:, 0]
    left = bank.library_exact(alpha, [0], [beta - step])[:, 0]
    change = (right - left) / (2 * step)
    sensitivity = np.linalg.norm(change - _orthogonal_projector_action(design, change))
    modes = abs(np.fft.rfft(data.U[[0, -1]], axis=1))
    return dict(
        s_beta=sensitivity / np.linalg.norm(design[:, 1]),
        relative_endpoint_field_change=np.linalg.norm(data.U[-1]-data.U[0]) / np.linalg.norm(data.U[0]),
        mode1_ratio=modes[1, 1]/modes[0, 1], mode2_ratio=modes[1, 2]/modes[0, 2],
        mode3_ratio=modes[1, 3]/modes[0, 3],
    )


def family_profile(noise, seed, *, measurement_seed=None):
    data, cfg, truth, counts, widths = settings("space", 4, noise, seed)
    alpha = truth.expected_alpha
    beta_true = truth.expected_terms[1][1]
    k = 2*np.pi*np.fft.fftfreq(len(data.x), data.dx)
    rows = []
    for family in ("riesz", "spectral_directional"):
        bank = build_bank(data, cfg, counts, widths, family, measurement_seed=measurement_seed)
        y = bank.target_exact(alpha)
        identity = bank.library_exact(alpha, [0], [0])[:, 0]
        training, validation = train_val_split(bank.n_points, cfg.val_fraction, seed)

        def fit(beta):
            derivative = bank.library_exact(alpha, [0], [beta])[:, 0]
            design = np.column_stack((identity, derivative))
            coef = _fit_ridge(design, y, training, cfg.ridge)
            return _val_rel_mse(design, y, coef, validation), coef

        # The positive interval excludes identity; no true order is injected.
        grid = np.linspace(cfg.beta_grid[1], cfg.beta_grid[-1], 61)
        scores = np.array([fit(beta)[0] for beta in grid])
        best_index = int(scores.argmin())
        best = float(grid[best_index])
        if 0 < best_index < len(grid)-1:
            refined = minimize_scalar(lambda beta: fit(beta)[0], method="bounded",
                                      bounds=(grid[best_index-1], grid[best_index+1]),
                                      options={"xatol": 1.e-7})
            if refined.fun < scores[best_index]:
                best = float(refined.x)
        score, coef = fit(best)
        symbol = -abs(k)**best if family == "riesz" else (1j*k)**best
        if len(k) % 2 == 0:
            symbol[len(k)//2] = symbol[len(k)//2].real
        modal = (np.exp(data.t[:, None] * (coef[0] + coef[1]*symbol)[None, :])
                 * np.fft.fft(data.U[0])[None, :])
        fitted = np.fft.ifft(modal, axis=1).real
        rows.append(dict(
            seed=seed, noise=noise, measurement_seed=measurement_seed,
            clean_sha256=field_hash(data.U), noisy_sha256=field_hash(bank.U),
            horizon=float(data.t[-1]), family=family, beta=best,
            signed_beta_displacement=best-beta_true, coef_identity=coef[0], coef_operator=coef[1],
            val_rel_mse=score, field_error=np.linalg.norm(fitted-data.U) / np.linalg.norm(data.U),
            boundary=int(best_index in (0, len(grid)-1)),
        ))
    return rows


def identity_substitution_scores(bank, selected, train_rows, val_rows, ridge, max_low_order=.5):
    """Compare a fitted small Riesz order against identity using only the constructed regression rows.

    This flags ambiguity in a fitted pair of linear terms. It imposes no lower
    bound on genuine fractional orders and does not select a new default model.
    """
    result = compare_identity_alternative(bank, selected, train_rows, val_rows, ridge,
                                         max_low_order=max_low_order)
    if result is None:
        return None
    keys = ("positive_order", "abs_correlation", "selected_exact_score",
            "identity_substitution_score", "relative_score_change")
    return {key: result[key] for key in keys}


def identity_comparison(record):
    selected = record["selected"]
    if tuple(selected["p_tuple"]) != (0, 0) or not 0 < min(selected["beta_tuple"]) <= .5:
        return None
    system, seed, noise = record["system"], record["seed"], record["noise"]
    data, cfg, _, counts, widths = settings(system, record["factor"], noise, seed)
    bank, _ = record_bank(record, allow_platform_roundoff=True)
    tr, va = train_val_split(bank.n_points, cfg.val_fraction, seed)
    result = identity_substitution_scores(bank, selected, tr, va, cfg.ridge)
    return dict(system=system, factor=record["factor"], seed=seed, noise=noise, **result)


def diagnostics(out, seeds, horizon_jobs):
    fitted = [load_fit(job) for job in sorted(horizon_jobs, key=fit_path) if job[2] in (5, 10)]
    geometry = []
    for system in SYSTEMS:
        for factor in (1, 4):
            for seed in seeds:
                data, cfg, truth, counts, widths = settings(system, factor, 0, seed)
                row = design_geometry(data, cfg, truth, counts, widths)
                row["analytic_reference_rel_error"] = None
                if seed == 0:
                    ref = mode_reference(data, system)
                    row["analytic_reference_rel_error"] = np.linalg.norm(data.U-ref) / np.linalg.norm(ref)
                geometry.append(dict(system=system, factor=factor, seed=seed, **row))
    write_csv(out / "window_geometry.csv", geometry)
    profiles = []
    for seed in seeds:
        for noise in (0, 5, 10):
            if noise or seed < 5:
                profiles.extend(family_profile(noise, seed))
    write_csv(out / "family_profiles.csv", profiles)
    substitutions = []
    for record in fitted:
        row = identity_comparison(record)
        if row is not None:
            substitutions.append(row)
    fields = ("system", "factor", "seed", "noise", "positive_order", "abs_correlation",
              "selected_exact_score", "identity_substitution_score", "relative_score_change")
    write_csv(out / "identity_substitutions.csv", substitutions, fields)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    cli.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    cli.add_argument("--stage", choices=["all", "horizon", "family", "diagnostics"], default="all")
    args = cli.parse_args()
    if args.workers < 1:
        cli.error("workers must be positive")
    check_values(cli, args, 'seeds')
    if args.stage == "family" and min(args.seeds) >= 5:
        cli.error("the family comparison requires at least one of its paired seeds 0 through 4")
    with output_directory(args.out):
        run(args)


def run(args):
    out = args.out
    environment = dict(
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        engine="original explicit weak rows", DE_popsize=7, DE_maxiter=24,
        horizon_factors=[1, 4], schema_version=1,
    )
    check_environment(out / "environment.json", environment,
                      any((out / "runs").glob("*.json")) or any((out / "wrong_family" / "runs").glob("*.json")))
    horizon_jobs = [
        (system, factor, noise, seed, out, "riesz")
        for seed in args.seeds for system in SYSTEMS for factor in (1, 4)
        for noise in ((0, 2, 5, 10) if factor == 1 else (0, 5, 10))
        if noise or seed < 5
    ]
    if args.stage in ("all", "horizon"):
        (out / "runs").mkdir(exist_ok=True)
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run_one, horizon_jobs))
        summarize(out, horizon_jobs)
    if args.stage in ("all", "family"):
        family_out = out / "wrong_family"
        jobs = [("space", 4, noise, seed, family_out, "spectral_directional")
                for noise in (0, 5, 10) for seed in args.seeds if seed < 5]
        matched = [load_fit(("space", 4, job[2], job[3], out, "riesz")) for job in jobs]
        if jobs:
            (family_out / "runs").mkdir(parents=True, exist_ok=True)
            with ProcessPoolExecutor(args.workers) as pool:
                list(pool.map(run_one, jobs))
            for job, correct in zip(jobs, matched):
                alternate = load_fit(job)
                for key in ("clean_sha256", "noisy_sha256", "grid", "tests", "widths"):
                    if correct[key] != alternate[key]:
                        raise ValueError(f"Family pair differs in {key}: {fit_path(job)}")
            summarize(family_out, jobs)
    if args.stage in ("all", "diagnostics"):
        diagnostics(out, args.seeds, horizon_jobs)


if __name__ == "__main__":
    main()
