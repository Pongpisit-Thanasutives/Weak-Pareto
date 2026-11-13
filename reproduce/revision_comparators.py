"""Paired publication-budget FADE comparisons and superunit replications.

From the supplement root:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
        python reproduce/revision_comparators.py --jobs 2

The primary FADE smoother has Gaussian standard deviation one sample on each
axis. Two samples are a prespecified bandwidth sensitivity. The temporal
edges use nearest-value extension and the spatial axis wraps periodically.
All arms see identical noisy observations for each (condition, seed).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import os
import platform
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter

from _repro_common import _attach_full_data_rel_l2, _config_for, matched_errors
from fpde_datasets import add_multiplicative_uniform_noise
from pareto_fde_discovery import run_pareto_discovery
from run_superunit_experiment import _run_one as run_superunit
from reproduce._revision_io import (
    OUTPUT_ROOT, check_environment, output_directory, read_checkpoint, write_checkpoint, write_csv, write_json,
)
from weak_pareto_fde_discovery import run_weak_pareto_discovery

FADE = "paper_FADE_tsfade_fft"
DEFAULT_DIR = OUTPUT_ROOT / "comparators"


def tasks():
    # Run the primary comparison first. Replicate the raw controls locally to
    # avoid assuming identical optimiser output across numerical environments.
    for sigma in (1.0, 0.0, 2.0):
        for seed in range(5):
            for method in ("strong", "weak"):
                yield ("fade10", method, sigma, seed)
    for seed in range(20):
        for method in ("strong", "weak"):
            yield ("superunit1", method, 0.0, seed)
    for seed in range(20):
        for method in ("strong", "weak"):
            yield ("fade20", method, 0.0, seed)


def run_task(task):
    experiment, method, sigma, seed = task
    started = time.perf_counter()
    row = dict(experiment=experiment, method=method, sigma=sigma, seed=seed)
    if experiment == "superunit1":
        selected = run_superunit(("Weak-Pareto" if method == "weak" else "Strong Pareto",
                                  1.0, seed, False))
        return dict(row, mode=selected["alpha_mode"], alpha=selected["alpha"],
                    beta=[selected["beta"]], powers=[0], coefficients=[selected["coefficient"]],
                    support_ok=True, branch_ok=selected["branch_recovered"],
                    operator_ok=selected["operator_recovered"], e_alpha=selected["e_alpha"],
                    e_beta=selected["e_beta"], e_coefficient=selected["e_coefficient_relative"],
                    fit=selected["full_data_rel_l2"], validation=selected["val_rel_mse"],
                    runtime_seconds=time.perf_counter()-started)
    noise = 10.0 if experiment == "fade10" else 20.0
    weak = method == "weak"
    data, cfg, truth = _config_for(FADE, noise, seed, False, weak=weak)
    noisy = add_multiplicative_uniform_noise(data.U, noise, seed)
    row["observed_sha256"] = hashlib.sha256(noisy.tobytes()).hexdigest()
    if sigma:
        noisy = gaussian_filter(noisy, sigma=(sigma, sigma), mode=("nearest", "wrap"))
    data = dataclasses.replace(data, U=noisy)
    cfg = dataclasses.replace(cfg, noise_percent=0.0,
                              exact_order_polish=weak and experiment == "fade20")
    if weak:
        summary = run_weak_pareto_discovery(data, cfg, test_budget="paper", verbose=False,
                                             export_selected_fde=False)
    else:
        summary = run_pareto_discovery(data, cfg, verbose=False, export_selected_fde=False)
        _attach_full_data_rel_l2(data, cfg, summary)
    selected = summary["selected"]
    m = matched_errors(FADE, selected, truth)
    cond = m["support_power_ok"]
    return dict(row, mode=selected["alpha_mode"], alpha=selected["alpha"],
                beta=list(selected["beta_tuple"]), powers=list(selected["p_tuple"]),
                coefficients=list(selected["coefficients"]), support_ok=cond,
                branch_ok=m["alpha_mode_ok"], operator_ok=m["operator_structure_ok"],
                e_alpha=m["e_alpha"] if cond else None, e_beta=m["e_beta_max"] if cond else None,
                e_coefficient=m["e_xi_max"] if cond else None,
                fit=m["full_data_rel_l2"], validation=m["val_rel_mse"],
                runtime_seconds=time.perf_counter()-started)


def wilson(n_true, n):
    z = NormalDist().inv_cdf(.975)
    p = n_true / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    delta = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return float(max(0,center-delta)), float(min(1,center+delta))


def aggregate(rows):
    summary = []
    groups = sorted({(r["experiment"],r["method"],r["sigma"]) for r in rows})
    for e,m,s in groups:
        grp = [r for r in rows if (r["experiment"],r["method"],r["sigma"])==(e,m,s)]
        n = len(grp)
        row = dict(experiment=e, method=m, sigma=s, n=n, n_errors=sum(r["support_ok"] for r in grp))
        for key in ("support","branch","operator"):
            k=sum(r[key+"_ok"] for r in grp)
            lo,hi=wilson(k,n)
            row.update({key+"_k":k,key+"_p":k/n,key+"_lo95":lo,key+"_hi95":hi})
        for key in ("e_alpha", "e_beta", "e_coefficient", "fit", "runtime_seconds"):
            vals=[r[key] for r in grp if r[key] is not None]
            row[key+"_mean"] = float(np.mean(vals)) if vals else None
            row[key+"_sd"] = float(np.std(vals,ddof=1)) if len(vals)>1 else None
        summary.append(row)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=DEFAULT_DIR)
    parser.add_argument("--jobs",type=int,default=1)
    args=parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    with output_directory(args.outdir):
        run(args)


def row_key(row):
    return row["experiment"], row["method"], row["sigma"], row["seed"]


def run(args):
    result = args.outdir / "per_seed.jsonl"
    environment = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                       threads={key: os.environ.get(key) for key in
                                ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    check_environment(args.outdir / "environment.json", environment, result.exists())
    done = read_checkpoint(result, row_key)
    planned = list(tasks())
    if set(done) - set(planned):
        raise ValueError("Comparator checkpoint has records outside the requested experiment")
    missing = [task for task in planned if task not in done]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(run_task, task): task for task in missing}
        for future in concurrent.futures.as_completed(futures):
            row = future.result()
            task = futures[future]
            if row_key(row) != task:
                raise ValueError(f"Unexpected result for task {task}")
            done[task] = row
            write_checkpoint(result, done)
            print(len(done), task, row["support_ok"], row["operator_ok"],
                  round(row["runtime_seconds"], 1), flush=True)
    rows = [done[key] for key in sorted(planned)]
    for case in ("fade10", "fade20"):
        for seed in sorted({r["seed"] for r in rows if r["experiment"] == case}):
            hashes = {r["observed_sha256"] for r in rows if r["experiment"] == case and r["seed"] == seed}
            if len(hashes) != 1:
                raise RuntimeError(f"Unpaired observations for {case}, seed {seed}")
    write_csv(args.outdir/"summary.csv", aggregate(rows))
    manifest=dict(**environment,
                  rows=len(rows),FADE_grid=[150,120],DE=dict(maxiter=24,popsize=7),
                  noise="independent multiplicative uniform with amplitude percent/100",
                  smooth_scales_in_grid_units=[0,1,2],primary_scale=1,
                  boundary=["nearest in time","periodic in space"], confidence="95% Wilson score, seed as unit",
                  fade10="exact-order polishing disabled; weak coefficients refit on all rows, strong fit scored on all rows",
                  fade20="full published weak/strong methods (weak exact-order polishing enabled)",
                  superunit="run_superunit_experiment._run_one, publication settings")
    write_json(args.outdir/"manifest.json", manifest)


if __name__ == "__main__":
    main()
