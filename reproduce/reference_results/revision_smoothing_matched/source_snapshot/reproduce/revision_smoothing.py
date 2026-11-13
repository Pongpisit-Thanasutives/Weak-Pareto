"""Paired, predeclared denoising sweep with matched exact all-row refits.

Run from the repository root (one worker and one BLAS thread)::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      PYTHONPATH=. python reproduce/revision_smoothing.py

Install requirements-denoising.txt for the mandatory NLM arm. This command never
substitutes a Gaussian filter when NLM is unavailable. Existing comparator
archives are untouched. Checkpoints are guarded by protocol/source hashes.
"""
from __future__ import annotations
import argparse
import copy
import dataclasses
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter

from denoising import DenoiseConfig, denoise_spacetime_field, estimate_noise_sigma
from fpde_datasets import add_multiplicative_uniform_noise
from pareto_fde_discovery import FractionalFeatureBank, run_pareto_discovery
from weak_pareto_fde_discovery import (
    build_weak_candidate_library, build_best_subset_pareto_problem,
    run_best_subset_pareto_de, fit_coefficients_for_structure,
)
try:
    from ._repro_common import _config_for, matched_errors
    from ._revision_io import (check_environment, check_values, output_directory,
        read_checkpoint, write_checkpoint, write_csv, write_json, OUTPUT_ROOT)
except ImportError:
    from _repro_common import _config_for, matched_errors
    from _revision_io import (check_environment, check_values, output_directory,
        read_checkpoint, write_checkpoint, write_csv, write_json, OUTPUT_ROOT)

FADE = "paper_FADE_tsfade_fft"
ARMS = ("gaussian0", "gaussian1", "gaussian2", "gaussian3", "gaussian4", "gaussian6", "nlm")
SOURCE_FILES = ("denoising.py", "fpde_derivatives.py", "fpde_datasets.py",
    "dataset_configs.py", "temporal_modes.py", "pareto_fde_discovery.py",
    "weak_pareto_fde_discovery.py", "reproduce/_repro_common.py",
    "reproduce/revision_smoothing.py")


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def json_clean(value):
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def smooth_observation(observed, arm, *, sigma_abs=None):
    """One observed-data-only transform, shared unchanged by both methods.

    NLM's patch radius 2 plus search radius 6 needs an eight-node halo. Time
    uses edge extension and space wraps, as in the Gaussian arms. Its internal
    reflected boundary lies outside every retained patch/search neighborhood.
    No percentile clipping is used. The original mean is restored after crop.
    """
    observed = np.asarray(observed, dtype=float)
    if observed.ndim != 2 or not np.all(np.isfinite(observed)):
        raise ValueError("a finite time-by-space array is required")
    if arm not in ARMS:
        raise ValueError(f"unknown denoising arm {arm!r}")
    if arm.startswith("gaussian"):
        width = int(arm.removeprefix("gaussian"))
        result = (observed.copy() if width == 0 else gaussian_filter(
            observed, sigma=(width, width), mode=("nearest", "wrap")))
        return result, {"effective_method": "none" if width == 0 else "gaussian",
            "width_grid_steps": width, "boundary_time": "edge", "boundary_space": "periodic"}
    if sigma_abs is None:
        sigma_abs = estimate_noise_sigma(observed, noise_percent=10.)
    halo = 8
    padded = np.pad(observed, ((halo, halo), (0, 0)), mode="edge")
    padded = np.pad(padded, ((0, 0), (halo, halo)), mode="wrap")
    cfg = DenoiseConfig(method="nlm", sigma=float(sigma_abs), sigma_factor=1.,
        transform="standardize", clip_percentiles=(0., 100.), preserve_mean=False)
    filtered, meta = denoise_spacetime_field(padded, config=cfg)
    if meta.get("effective_method") != "nlm" or meta.get("fallback_reason"):
        raise RuntimeError(f"the declared NLM arm did not use NLM: {meta}")
    result = filtered[halo:-halo, halo:-halo].copy()
    result += float(np.mean(observed) - np.mean(result))
    return result, {**meta, "boundary_time": "edge", "boundary_space": "periodic",
        "halo": halo, "patch_size": 5, "patch_distance": 6, "fast_mode": True,
        "h_rule": "max(0.6*sigma_scaled,0.03)", "clip_percentiles": [0., 100.],
        "preserve_mean_after_crop": True, "backend": "skimage.restoration.denoise_nl_means",
        "backend_version": importlib.metadata.version("scikit-image"),
        "sigma_source": "rho*sqrt(mean(observed**2)/(3*(1+rho**2/3)));rho=0.10"}


def distortion_diagnostics(clean, observed, smoothed, arm, sigma_abs):
    """Apply the same arm to noiseless data; do not relabel noisy error as bias.

    The NLM absolute sigma is frozen at the observed-data estimate. Truth is
    used only here for reporting, never to select/calibrate a denoising arm.
    """
    clean_filtered, _ = smooth_observation(clean, arm, sigma_abs=sigma_abs)
    norm = float(np.linalg.norm(clean))
    return {"observed_rel_l2": float(np.linalg.norm(observed-clean)/norm),
        "denoised_rel_l2": float(np.linalg.norm(smoothed-clean)/norm),
        "noiseless_filter_distortion_rel_l2": float(np.linalg.norm(clean_filtered-clean)/norm),
        "noiseless_filtered_sha256": array_hash(clean_filtered)}


def pointwise_exact_bank(data, config, selected):
    """Singleton grids evaluate selected orders directly, without interpolation."""
    cfg = dataclasses.replace(config, alpha_grid=(float(selected["alpha"]),),
        beta_grid=tuple(sorted(set(map(float, selected["beta_tuple"])))),
        noise_percent=0., smooth_sigma_t=0., smooth_sigma_x=0.)
    bank = FractionalFeatureBank(data, cfg)
    bank.precompute(verbose=False)
    return bank


def all_row_residual(bank, selected, *, exact):
    alpha, mode = float(selected["alpha"]), selected["alpha_mode"]
    p, beta = selected["p_tuple"], selected["beta_tuple"]
    if exact and hasattr(bank, "target_exact"):
        y = bank.target_exact(alpha, alpha_mode=mode)
        X = bank.library_exact(alpha, p, beta, alpha_mode=mode)
    else:
        y = bank.target(alpha, alpha_mode=mode)
        X = bank.library(p, beta)
    finite = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    return float(np.linalg.norm(y[finite]-X[finite]@np.asarray(selected["coefficients"])) /
        (np.linalg.norm(y[finite])+1e-14)), int(np.count_nonzero(finite))


def exact_refit(bank, selected, ridge):
    final = copy.deepcopy(selected)
    terms = list(zip(final["p_tuple"], final["beta_tuple"]))
    coef, rel = fit_coefficients_for_structure(bank, final["alpha"], terms,
        ridge=ridge, alpha_mode=final["alpha_mode"])
    final["coefficients"] = coef.tolist()
    final["full_data_rel_l2"] = rel
    # The previous equation string described the pre-refit coefficients.
    final.pop("equation", None)
    return final


def run_pair(seed, arm, input_dir):
    data, cfg, truth = _config_for(FADE, 10., seed, False, weak=True)
    cfg = dataclasses.replace(cfg, noise_percent=0., exact_order_polish=False,
        exact_order_refit=False, smooth_sigma_t=0., smooth_sigma_x=0.)
    clean = np.asarray(data.U)
    observed = add_multiplicative_uniform_noise(clean, 10., seed)
    sigma_abs = estimate_noise_sigma(observed, noise_percent=10.)
    smoothed, denoiser = smooth_observation(observed, arm, sigma_abs=sigma_abs)
    diagnostic = distortion_diagnostics(clean, observed, smoothed, arm, sigma_abs)
    input_dir.mkdir(exist_ok=True)
    input_path = input_dir / f"{arm}_seed{seed}.npz"
    np.savez_compressed(input_path, clean=clean, observed=observed, denoised=smoothed,
        t=data.t, x=data.x)
    data = dataclasses.replace(data, U=smoothed)
    results = []
    for method in ("strong", "weak"):
        started = time.perf_counter()
        if method == "weak":
            bank = build_weak_candidate_library(data, cfg, test_budget="paper", verbose=False)
            problem = build_best_subset_pareto_problem(bank, cfg)
            summary = run_best_subset_pareto_de(problem, cfg, data=data, verbose=False,
                export_selected_fde=False)
            exact_bank = bank
        else:
            summary = run_pareto_discovery(data, cfg, verbose=False, export_selected_fde=False)
            bank = FractionalFeatureBank(data, cfg)
            bank.precompute(verbose=False)
            exact_bank = pointwise_exact_bank(data, cfg, summary["selected"])
        selection = copy.deepcopy(summary["selected"])
        selection_fit, n_rows = all_row_residual(bank, selection, exact=False)
        final = exact_refit(exact_bank, selection, cfg.ridge)
        final_fit, n_exact = all_row_residual(exact_bank, final, exact=True)
        if not np.isclose(final_fit, final["full_data_rel_l2"], rtol=1e-10, atol=1e-12):
            raise RuntimeError("exact-refit residual failed independent recomputation")
        selection_metrics = matched_errors(FADE, selection, truth)
        final_metrics = matched_errors(FADE, final, truth)
        row = {"arm": arm, "seed": seed, "method": method,
            "noisy_input_sha256": array_hash(observed), "denoised_input_sha256": array_hash(smoothed),
            "clean_input_sha256": array_hash(clean), "input_file": str(input_path.name),
            "denoiser": denoiser, "diagnostics": diagnostic,
            "selection": selection, "selection_metrics": selection_metrics,
            "selection_all_row_interpolated_rel_l2": selection_fit,
            "final": final, "final_metrics": final_metrics,
            "final_all_row_exact_rel_l2": final_fit,
            "selection_rows": n_rows, "final_rows": n_exact,
            "runtime_seconds": time.perf_counter()-started,
            "summary": summary}
        results.append(json_clean(row))
        print(f"{arm} seed={seed} {method}: c={final['c']} support={final_metrics['support_power_ok']} "
            f"full={final_metrics['operator_structure_ok']} fit={final_fit:.5g} "
            f"seconds={time.perf_counter()-started:.1f}", flush=True)
    return results


def aggregate(rows):
    output = []
    for arm in ARMS:
        for method in ("strong", "weak"):
            group = [r for r in rows if r["arm"] == arm and r["method"] == method]
            if not group:
                continue
            support = [r for r in group if r["final_metrics"]["support_power_ok"]]
            row = {"arm": arm, "method": method, "n": len(group),
                "support": len(support),
                "complete": sum(r["final_metrics"]["operator_structure_ok"] for r in group),
                "n_conditioned_errors": len(support)}
            for name, vals in {
                "e_beta": [r["final_metrics"]["e_beta_max"] for r in support],
                "e_xi": [r["final_metrics"]["e_xi_max"] for r in support],
                "e_xi_selection": [r["selection_metrics"]["e_xi_max"] for r in support],
                "e_alpha": [r["final_metrics"]["e_alpha"] for r in support],
                "fit_final": [r["final_all_row_exact_rel_l2"] for r in group],
                "fit_selection": [r["selection_all_row_interpolated_rel_l2"] for r in group],
                "validation_selection": [r["selection"]["val_rel_mse"] for r in group],
                "noiseless_distortion": [r["diagnostics"]["noiseless_filter_distortion_rel_l2"] for r in group],
                "denoised_field_error": [r["diagnostics"]["denoised_rel_l2"] for r in group],
            }.items():
                row[name+"_mean"] = float(np.mean(vals)) if vals else None
                row[name+"_sd"] = float(np.std(vals, ddof=1)) if len(vals)>1 else None
            output.append(row)
    return output


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in SOURCE_FILES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT/"revision_smoothing_matched")
    args = parser.parse_args()
    check_values(parser, args, "seeds", "arms")
    if any(os.environ.get(key) != "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")):
        parser.error("set OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1")
    from skimage.restoration import denoise_nl_means  # fail before long computation
    assert callable(denoise_nl_means)
    environment = {"schema": "matched-smoothing-v1", "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_image": importlib.metadata.version("scikit-image"), "source_sha256": source_hashes(),
        "threads": {k: os.environ[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "workers": 1, "benchmark": FADE, "noise_percent": 10., "seeds": args.seeds,
        "arms": args.arms, "test_budget": "paper", "maxiter": 24, "popsize": 7,
        "order_polish": False, "final_refit": "exact operators, all finite rows, normalized ridge=0.001, both libraries",
        "selection_metrics": "training fit and interpolated operators; retained separately; never used after refit",
        "smoother_selection": "all arms predeclared; no selection using truth or recovery",
        "error_conditioning": "order/coefficient errors require recovered support; full recovery also requires temporal branch and order tolerances 0.15",
        "residual_warning": "weak and pointwise residuals use different rows and are not directly comparable"}
    with output_directory(args.out):
        checkpoint = args.out/"runs.jsonl"
        records = read_checkpoint(checkpoint, lambda r: (r["arm"], r["seed"], r["method"]))
        check_environment(args.out/"manifest.json", environment, bool(records))
        for arm in args.arms:
            for seed in args.seeds:
                keys = [(arm, seed, method) for method in ("strong", "weak")]
                if all(key in records for key in keys):
                    continue
                for row in run_pair(seed, arm, args.out/"inputs"):
                    records[(arm, seed, row["method"])] = row
                write_checkpoint(checkpoint, records)
                write_json(args.out/"aggregate.json", aggregate(list(records.values())))
        if source_hashes() != environment["source_sha256"]:
            raise RuntimeError("source files changed during computation; inspect archive provenance")
        rows = aggregate(list(records.values()))
        write_json(args.out/"aggregate.json", rows)
        write_csv(args.out/"aggregate.csv", rows)
        print(f"Completed {len(records)} fits: {args.out}", flush=True)


if __name__ == "__main__":
    main()
