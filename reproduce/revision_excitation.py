#!/usr/bin/env python3
"""Prespecified eight-mode Riesz control, with a fixed-time-operator diagnostic.

From Supplementary_Code (the final run has 160 noisy and four clean fits)::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
        python reproduce/revision_excitation.py --workers 2

The unrestricted fit is the discovery result. The paired oracle fit knows the
true temporal order and mode, but still searches RHS powers, orders and support.
The prescribed spectrum changes excitation only; the original grids, forward
discretization, equation, weak tests, regularization and search budget are kept.
An independent modal reference quantifies the shared-L1 generator discrepancy.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.special import gamma

from fpde_datasets import add_multiplicative_uniform_noise
from pareto_fde_discovery import config_to_dict
from reproduce._repro_common import matched_errors
from reproduce._revision_io import (OUTPUT_ROOT, check_environment, check_values,
                                    output_directory, write_csv)
from reproduce.revision_independent_noise import MEASUREMENT_NAMESPACE, measurement_seed
from reproduce.revision_riesz import (SYSTEMS, build_bank, design_geometry,
                                     field_hash, mode_reference, save_json, settings, wilson)
from weak_pareto_fde_discovery import (build_best_subset_pareto_problem,
                                     run_best_subset_pareto_de)

PROTOCOL = {
    "schema_version": 1,
    "modes": list(range(1, 9)),
    "amplitude": "m**(-1/2)",
    "phase_radians": [0.4 * (m - 1) for m in range(1, 9)],
    "initial_perturbation": "original smoothed Gaussian perturbation, seed 0..19",
    "normalization": "match the original initial mean and centered L2 norm per seed",
    "generator": "original exponential (space) and modal Caputo L1 (time_space)",
    "reference": "independent exponential / positive Laplace-density Mittag-Leffler solution",
    "measurement_namespace": MEASUREMENT_NAMESPACE,
    "noise_percent": [5, 10],
    "seeds": list(range(20)),
    "clean_seeds": [0],
    "methods": ["unrestricted", "oracle_time"],
    "oracle_time": "known true alpha AND branch; otherwise unchanged RHS search",
    "unchanged": ["equation", "grid", "horizon", "weak test widths and counts",
                  "ridge", "RHS powers and support search", "DE budget", "selector"],
    "no_posthoc_selection": True,
}


def richer_initial_condition(original):
    """Replace the deterministic three-mode base, retain its random perturbation."""
    x = original.x
    phase = 2.0 * np.pi * x / original.Lx
    original_base = .8*np.sin(phase) + .45*np.cos(2*phase) + .25*np.sin(3*phase + .4)
    smoothing = np.exp(-40*np.fft.fftfreq(len(x))**2)
    smoothed_base = np.fft.ifft(np.fft.fft(original_base)*smoothing).real
    perturbation = original.U[0] - smoothed_base
    rich = sum(np.sin(m*phase + .4*(m-1))/np.sqrt(m) for m in range(1, 9)) + perturbation
    rich -= rich.mean()
    rich *= np.linalg.norm(original.U[0] - original.U[0].mean()) / np.linalg.norm(rich)
    return rich + original.U[0].mean()


def propagate(original, u0, system):
    """Use the original benchmark's modal time integrator with the new field."""
    k = 2*np.pi*np.fft.fftfreq(len(original.x), original.dx)
    u0hat = np.fft.fft(u0)
    if system == "space":
        modal = np.exp(original.t[:, None]*(.04-.18*abs(k)**1.65))*u0hat
    elif system == "time_space":
        alpha = .82
        lam = .03-.12*abs(k)**1.55
        coefficient = original.dt**(-alpha)/gamma(2-alpha)
        weights = np.diff(np.arange(len(original.t)+1, dtype=float)**(1-alpha))
        modal = np.empty(original.U.shape, dtype=complex)
        modal[0] = u0hat
        for n in range(1, len(original.t)):
            history = np.zeros(len(k), dtype=complex)
            for j in range(1, n):
                history += weights[j]*(modal[n-j]-modal[n-j-1])
            modal[n] = coefficient*(modal[n-1]-history)/(coefficient-lam)
    else:
        raise ValueError(f"Unknown system: {system}")
    return replace(original, U=np.fft.ifft(modal, axis=1).real)


def refined_reference(data, system):
    """Higher quadrature order/range, independent of the primary modal recurrence."""
    if system == "space":
        return mode_reference(data, system)
    alpha = .82
    k = 2*np.pi*np.fft.fftfreq(len(data.x), data.dx)
    lam = .03-.12*abs(k)**1.55
    q, weights = np.polynomial.legendre.leggauss(24)
    edges = np.arange(-68, 49)
    log_rates = (edges[:, None] + .5*(1+q)).ravel()
    g = np.exp(alpha*log_rates)
    density = (np.tile(.5*weights, len(edges))*np.sin(np.pi*alpha)/np.pi*g /
               (g*g + 2*g*np.cos(np.pi*alpha) + 1))
    amplitude = np.ones(data.U.shape)
    for j, value in enumerate(lam):
        if value > 0:
            z = value*data.t**alpha
            amplitude[:, j] = sum(z**p/gamma(1+alpha*p) for p in range(32))
        elif value < 0:
            rates = (-value)**(1/alpha)*np.exp(log_rates)
            amplitude[:, j] = np.exp(-data.t[:, None]*rates)@density
    amplitude[0] = 1.
    return np.fft.ifft(amplitude*np.fft.fft(data.U[0])[None, :], axis=1).real


def fixed_temporal_config(cfg, true_alpha):
    """An oracle diagnostic, never the unrestricted discovery configuration."""
    return replace(cfg, alpha_grid=(float(true_alpha),))


def _record_path(out, system, noise, seed, method):
    return out / "runs" / f"{system}_n{noise:g}_s{seed:03}_{method}.json"


def prepare_field(out, system, seed):
    original, cfg, truth, counts, widths = settings(system, 1, 0, seed)
    data = propagate(original, richer_initial_condition(original), system)
    reference = mode_reference(data, system)
    refined = refined_reference(data, system)
    reference_error = float(np.linalg.norm(data.U-reference)/np.linalg.norm(reference))
    quadrature_error = float(np.linalg.norm(reference-refined)/np.linalg.norm(refined))
    if quadrature_error > 1e-10:
        raise RuntimeError(f"Independent modal quadrature has not converged: {quadrature_error}")
    geometry = design_geometry(data, cfg, truth, counts, widths)
    baseline_geometry = design_geometry(original, cfg, truth, counts, widths)
    metadata = dict(system=system, seed=seed, grid=list(data.U.shape),
                    horizon=float(data.t[-1]), tests=list(counts), widths=list(widths),
                    clean_sha256=field_hash(data.U), original_sha256=field_hash(original.U),
                    reference_sha256=field_hash(reference),
                    reference_relative_l2=reference_error,
                    reference_quadrature_relative_l2=quadrature_error,
                    geometry=geometry, baseline_geometry=baseline_geometry,
                    original_initial_mean=float(original.U[0].mean()),
                    rich_initial_mean=float(data.U[0].mean()),
                    original_initial_centered_norm=float(np.linalg.norm(original.U[0]-original.U[0].mean())),
                    rich_initial_centered_norm=float(np.linalg.norm(data.U[0]-data.U[0].mean())))
    field_path = out / "fields" / f"{system}_s{seed:03}.npz"
    if not field_path.exists():
        np.savez_compressed(field_path, U=data.U, original_U=original.U, reference_U=reference,
                            t=data.t, x=data.x)
    else:
        with np.load(field_path) as cached:
            if field_hash(cached["U"]) != metadata["clean_sha256"]:
                raise ValueError(f"Cached field differs: {field_path}")
    save_json(out / "fields" / f"{system}_s{seed:03}.json", metadata)
    return data, cfg, truth, counts, widths, metadata


def fit_seed(task):
    system, seed, noises, out = task
    data, base_cfg, truth, counts, widths, metadata = prepare_field(out, system, seed)
    paths = []
    separate_seed = measurement_seed(seed)
    for noise in noises:
        observed = add_multiplicative_uniform_noise(data.U, noise, separate_seed)
        observed_path = out / "fields" / f"{system}_n{noise:g}_s{seed:03}_observed.npz"
        if not observed_path.exists():
            np.savez_compressed(observed_path, U=observed)
        for method in PROTOCOL["methods"]:
            cfg = replace(base_cfg, noise_percent=float(noise))
            if method == "oracle_time":
                cfg = fixed_temporal_config(cfg, truth.expected_alpha)
            path = _record_path(out, system, noise, seed, method)
            expected = dict(system=system, seed=seed, noise=noise, method=method,
                            measurement_seed=separate_seed, config=config_to_dict(cfg),
                            clean_sha256=metadata["clean_sha256"], noisy_sha256=field_hash(observed))
            paths.append(path)
            if path.exists():
                cached = json.loads(path.read_text())
                if any(cached.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Cached fit differs: {path}")
                continue
            start = time.perf_counter()
            bank = build_bank(data, cfg, counts, widths, "riesz", measurement_seed=separate_seed)
            np.testing.assert_array_equal(bank.U, observed)
            bank.precompute(verbose=False)
            problem = build_best_subset_pareto_problem(bank, cfg)
            result = run_best_subset_pareto_de(problem, cfg, data=data, verbose=False,
                                              export_selected_fde=False)
            selected = result["selected"]
            if method == "oracle_time" and abs(selected["alpha"]-truth.expected_alpha) > 1e-12:
                raise AssertionError("The oracle diagnostic changed its fixed temporal order")
            metrics = matched_errors(SYSTEMS[system], selected, truth)
            save_json(path, dict(**expected, metadata=metadata, selected=selected, metrics=metrics,
                                elapsed_seconds=time.perf_counter()-start,
                                relative_noise_rms=float(np.linalg.norm(observed-data.U)/np.linalg.norm(data.U)),
                                best_by_c=result["best_by_c"], pareto_sizes=list(map(int, result["pareto"]))))
            print(f"{path.stem}: support={int(metrics['support_power_ok'])} "
                  f"complete={int(metrics['operator_structure_ok'])} "
                  f"alpha={selected['alpha']:.6f} seconds={time.perf_counter()-start:.1f}", flush=True)
    return paths


def summarize(out, paths):
    groups = {}
    records = []
    for path in paths:
        row = json.loads(path.read_text())
        groups.setdefault((row["system"], row["noise"], row["method"]), []).append(row)
        records.append(dict(system=row["system"], noise=row["noise"], seed=row["seed"],
                            method=row["method"], alpha=row["selected"]["alpha"],
                            **row["metrics"], relative_noise_rms=row["relative_noise_rms"]))
    summaries = []
    for (system, noise, method), rows in sorted(groups.items()):
        n = len(rows)
        support = sum(r["metrics"]["support_power_ok"] for r in rows)
        complete = sum(r["metrics"]["operator_structure_ok"] for r in rows)
        supported = [r for r in rows if r["metrics"]["support_power_ok"]]
        row = dict(system=system, noise=noise, method=method, n=n, support=support,
                   complete=complete, support_wilson_low=wilson(support,n)[0],
                   support_wilson_high=wilson(support,n)[1], complete_wilson_low=wilson(complete,n)[0],
                   complete_wilson_high=wilson(complete,n)[1],
                   alpha_mean=float(np.mean([r["selected"]["alpha"] for r in rows])),
                   alpha_min=float(min(r["selected"]["alpha"] for r in rows)),
                   alpha_max=float(max(r["selected"]["alpha"] for r in rows)),
                   lower_alpha_bound_hits=sum(abs(r["selected"]["alpha"]-r["config"]["alpha_grid"][0])<1e-6
                                              for r in rows) if method=="unrestricted" else 0,
                   alpha_mode_hits=sum(r["metrics"]["alpha_mode_ok"] for r in rows),
                   rich_s_beta_mean=float(np.mean([r["metadata"]["geometry"]["s_beta"] for r in rows])),
                   baseline_s_beta_mean=float(np.mean([r["metadata"]["baseline_geometry"]["s_beta"] for r in rows])),
                   endpoint_change_mean=float(np.mean([r["metadata"]["geometry"]["relative_endpoint_field_change"] for r in rows])),
                   reference_relative_l2_max=max(r["metadata"]["reference_relative_l2"] for r in rows),
                   noise_rms_mean=float(np.mean([r["relative_noise_rms"] for r in rows])))
        for key in ("e_alpha", "e_beta_max", "e_xi_l2", "full_data_rel_l2"):
            values = [r["metrics"][key] for r in supported]
            row[key+"_conditional_mean"] = float(np.mean(values)) if values else None
            row[key+"_conditional_sd"] = float(np.std(values, ddof=1)) if len(values)>1 else None
        summaries.append(row)
    write_csv(out/"summary.csv", summaries)
    write_csv(out/"per_run.csv", records)
    save_json(out/"summary.json", summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT/"excitation")
    parser.add_argument("--systems", choices=list(SYSTEMS), nargs="+", default=list(SYSTEMS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--noises", type=float, nargs="+", default=[5., 10.])
    parser.add_argument("--clean-seeds", type=int, nargs="*", default=[0])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    check_values(parser, args, "systems", "seeds", "noises")
    if args.workers < 1 or any(noise<0 for noise in args.noises):
        parser.error("workers must be positive and noise levels nonnegative")
    if len(args.clean_seeds) != len(set(args.clean_seeds)) or any(s<0 for s in args.clean_seeds):
        parser.error("clean seeds must be distinct and nonnegative")
    with output_directory(args.out):
        (args.out/"runs").mkdir(exist_ok=True)
        (args.out/"fields").mkdir(exist_ok=True)
        environment = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                           protocol=PROTOCOL,
                           driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        check_environment(args.out/"environment.json", environment, any((args.out/"runs").glob("*.json")))
        save_json(args.out/"protocol.json", PROTOCOL)
        tasks = [(system, seed, sorted(set(args.noises + ([0.] if seed in args.clean_seeds else []))), args.out)
                 for system in args.systems for seed in args.seeds]
        for system in args.systems:
            tasks += [(system, seed, [0.], args.out) for seed in args.clean_seeds if seed not in args.seeds]
        with ProcessPoolExecutor(args.workers) as pool:
            paths = [path for group in pool.map(fit_seed, tasks) for path in group]
        summarize(args.out, paths)


if __name__ == "__main__":
    main()
