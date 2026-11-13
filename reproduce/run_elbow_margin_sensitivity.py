#!/usr/bin/env python3
"""Reproduce the two-point elbow-margin sensitivity reported in the appendix.

When an elbow front contains only support sizes c=1 and c=2, Weak-Pareto
accepts the larger model only if

    Delta_12 = log10(E_1^*) - log10(E_2^*) > m_2,

where E_c^* is the best variance-normalised validation error at support size c.
The publication default is m_2=0.15. This script recomputes the paper-budget
c=1,2 fronts and evaluates the same candidates at m_2 in {0.10, 0.15, 0.20}.
The c=2 candidate parameters are selection-stage values from these restricted
fronts; the manuscript main results come from the subsequent full search and
refinement and can therefore differ.

By default, only the 10% table in the manuscript is regenerated. Use
``--all-noise`` for all reported main-benchmark noise levels. Use
``--verify-full-rd-space`` to rerun the complete space-fractional RD selector at
10% noise for all three margins; this independently verifies the reported
5/5, 3/5, 1/5 support/power sensitivity and 0/5 operator recovery.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy

from reproduce._revision_io import check_output
from _repro_common import (
    MAIN_BENCHMARKS,
    NICE_NAME,
    _config_for,
    default_seeds,
    matched_errors,
)
from weak_pareto_fde_discovery import run_weak_pareto_discovery

MARGINS = (0.10, 0.15, 0.20)
RD_SPACE = "synthetic_space_fractional_RD"
NOISE_BY_BENCHMARK = {
    "paper_FADE_tsfade_fft": (0.0, 1.0, 5.0, 10.0, 20.0),
    "synthetic_space_fractional_RD": (2.0, 5.0, 10.0),
    "synthetic_time_space_fractional_RD": (2.0, 5.0, 10.0),
    "synthetic_fractional_burgers": (0.0, 1.0, 5.0, 10.0, 20.0),
}


def _two_point_front(job: tuple[str, float, int, bool]) -> dict:
    name, noise, seed, fast = job
    data, cfg, truth = _config_for(
        name, noise, seed, fast, weak=True, overrides={"auto_stop": False}
    )
    # The two-point rule acts on selection-stage fronts, before exact-order
    # polishing/refitting. Restricting cmax to two reproduces precisely the two
    # candidates to which the rule is applied.
    cfg = dataclasses.replace(
        cfg, cmax=2, exact_order_refit=False, exact_order_polish=False
    )
    summary = run_weak_pareto_discovery(data, cfg, test_budget="paper", verbose=False)
    progress = {int(r["c"]): float(r["val_rel_mse"])
                for r in summary["support_size_progress"]}
    if 1 not in progress or 2 not in progress:
        raise RuntimeError(f"missing c=1 or c=2 front for {name}, seed={seed}")
    e1, e2 = progress[1], progress[2]
    delta12 = math.log10(e1) - math.log10(e2)

    c2 = dict(summary["best_by_c"]["2"])
    metrics = matched_errors(name, c2, truth)
    return {
        "benchmark": NICE_NAME[name],
        "dataset": name,
        "noise_percent": float(noise),
        "seed": int(seed),
        "val_c1": e1,
        "val_c2": e2,
        "delta12": delta12,
        **{f"clears_m{m:.2f}": bool(delta12 > m) for m in MARGINS},
        "c2_alpha_mode": str(c2.get("alpha_mode", "")),
        "c2_alpha": float(c2["alpha"]),
        "c2_p_tuple": json.dumps([int(v) for v in c2["p_tuple"]]),
        "c2_beta_tuple": json.dumps([float(v) for v in c2["beta_tuple"]]),
        "c2_support_power_ok": bool(metrics["support_power_ok"]),
        "c2_operator_structure_ok": bool(metrics["operator_structure_ok"]),
        "c2_e_alpha": float(metrics["e_alpha"]),
        "c2_e_beta_max": float(metrics["e_beta_max"]),
    }


def _full_rd_space(job: tuple[float, int, bool]) -> dict:
    margin, seed, fast = job
    data, cfg, truth = _config_for(
        RD_SPACE,
        10.0,
        seed,
        fast,
        weak=True,
        overrides={"two_point_elbow_margin": float(margin)},
    )
    summary = run_weak_pareto_discovery(data, cfg, test_budget="paper", verbose=False)
    selected = dict(summary["selected"])
    metrics = matched_errors(RD_SPACE, selected, truth)
    return {
        "margin": float(margin),
        "seed": int(seed),
        "selected_c": int(len(selected["p_tuple"])),
        "support_power_ok": bool(metrics["support_power_ok"]),
        "operator_structure_ok": bool(metrics["operator_structure_ok"]),
        "e_alpha": float(metrics["e_alpha"]),
        "e_beta_max": float(metrics["e_beta_max"]),
        "selected_alpha_mode": str(selected.get("alpha_mode", "")),
        "selected_alpha": float(selected["alpha"]),
        "selected_p_tuple": json.dumps([int(v) for v in selected["p_tuple"]]),
        "selected_beta_tuple": json.dumps([float(v) for v in selected["beta_tuple"]]),
        "stop_reason": str(summary.get("auto_stop", {}).get("reason", "")),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/elbow_margin_sensitivity")
    ap.add_argument("--all-noise", action="store_true",
                    help="reproduce the complete archived noise-level audit")
    ap.add_argument("--verify-full-rd-space", action="store_true",
                    help="rerun the complete 10%% space-RD selector for all margins")
    ap.add_argument("--fast", action="store_true",
                    help="two seeds and reduced differential-evolution budget")
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be a positive integer")

    out = Path(args.out)
    check_output(out)
    seeds = default_seeds(args.fast)
    jobs: list[tuple[str, float, int, bool]] = []
    for name in MAIN_BENCHMARKS:
        noises = NOISE_BY_BENCHMARK[name] if args.all_noise else (10.0,)
        jobs.extend((name, noise, seed, args.fast) for noise in noises for seed in seeds)

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(_two_point_front, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            rows.append(row)
            print(
                f"[{i}/{len(futures)}] {row['benchmark']} "
                f"noise={row['noise_percent']:g}% seed={row['seed']} "
                f"Delta12={row['delta12']:.4f}",
                flush=True,
            )

    rows.sort(key=lambda r: (r["benchmark"], r["noise_percent"], r["seed"]))
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "c12_per_seed.csv", rows)

    groups: dict[tuple[str, float], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["benchmark"], row["noise_percent"]), []).append(row)
    summary_rows = []
    for (benchmark, noise), group in sorted(groups.items()):
        summary_rows.append({
            "benchmark": benchmark,
            "noise_percent": noise,
            "min_delta12": min(r["delta12"] for r in group),
            "max_delta12": max(r["delta12"] for r in group),
            "n": len(group),
            **{f"c2_clears_m{m:.2f}": sum(bool(r[f"clears_m{m:.2f}"]) for r in group)
               for m in MARGINS},
        })
    _write_csv(out / "summary.csv", summary_rows)

    rd_c2 = [
        r for r in rows
        if r["dataset"] == RD_SPACE and abs(float(r["noise_percent"]) - 10.0) < 1e-12
    ]
    if rd_c2:
        _write_csv(out / "rd_space_c2_candidates_10pct.csv", rd_c2)

    full_rows: list[dict] = []
    if args.verify_full_rd_space:
        full_jobs = [(margin, seed, args.fast) for margin in MARGINS for seed in seeds]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(_full_rd_space, job) for job in full_jobs]
            for i, future in enumerate(as_completed(futures), 1):
                row = future.result()
                full_rows.append(row)
                print(
                    f"[full {i}/{len(futures)}] RD(space) m2={row['margin']:.2f} "
                    f"seed={row['seed']} c={row['selected_c']} "
                    f"SP={int(row['support_power_ok'])} OP={int(row['operator_structure_ok'])}",
                    flush=True,
                )
        full_rows.sort(key=lambda r: (r["margin"], r["seed"]))
        _write_csv(out / "rd_space_full_selector_10pct.csv", full_rows)
        full_summary = []
        for margin in MARGINS:
            group = [r for r in full_rows if abs(r["margin"] - margin) < 1e-12]
            full_summary.append({
                "margin": margin,
                "n": len(group),
                "support_power_recovery": sum(bool(r["support_power_ok"]) for r in group),
                "operator_structure_recovery": sum(bool(r["operator_structure_ok"]) for r in group),
            })
        _write_csv(out / "rd_space_full_selector_summary.csv", full_summary)

    with (out / "environment.json").open("w") as handle:
        json.dump({
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "fast": bool(args.fast),
            "all_noise": bool(args.all_noise),
            "verify_full_rd_space": bool(args.verify_full_rd_space),
            "margins": list(MARGINS),
        }, handle, indent=2)

    print("\n10% manuscript rows:")
    for row in summary_rows:
        if abs(float(row["noise_percent"]) - 10.0) > 1e-12:
            continue
        print(
            f"{row['benchmark']:28s} "
            f"{row['min_delta12']:.3f}--{row['max_delta12']:.3f}  "
            + "  ".join(f"{row[f'c2_clears_m{m:.2f}']}/{row['n']}" for m in MARGINS)
        )
    if full_rows:
        print("\nFull-selector RD(space), 10%:")
        for margin in MARGINS:
            group = [r for r in full_rows if abs(r["margin"] - margin) < 1e-12]
            sp = sum(bool(r["support_power_ok"]) for r in group)
            op = sum(bool(r["operator_structure_ok"]) for r in group)
            print(f"m2={margin:.2f}: support/power {sp}/{len(group)}, operator {op}/{len(group)}")

    print(f"\nwrote {out / 'c12_per_seed.csv'}")
    print(f"wrote {out / 'summary.csv'}")
    print(f"wrote {out / 'environment.json'}")


if __name__ == "__main__":
    main()
