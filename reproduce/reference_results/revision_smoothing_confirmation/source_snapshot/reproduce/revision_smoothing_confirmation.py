"""Frozen, paired confirmation of raw weak versus Gaussian-4 pointwise discovery.

This command has exactly two arms and twenty new seeds (100--119). It cannot
select a denoiser, bandwidth, seed subset or search budget from the results.
Run from the repository root::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
      python reproduce/revision_smoothing_confirmation.py

``--prepare-only`` writes and checks the protocol, environment and source
snapshot before fitting. Re-running the same command resumes completed pairs.
"""
from __future__ import annotations
import argparse
import copy
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import scipy
from scipy.stats import norm, t as student_t

from fpde_datasets import add_multiplicative_uniform_noise
from pareto_fde_discovery import FractionalFeatureBank, run_pareto_discovery, config_to_dict
from weak_pareto_fde_discovery import (
    build_weak_candidate_library, build_best_subset_pareto_problem,
    run_best_subset_pareto_de,
)
try:
    from ._repro_common import _config_for, matched_errors
    from ._revision_io import (OUTPUT_ROOT, output_directory, check_environment,
        read_checkpoint, write_checkpoint, write_json, write_csv)
    from .revision_smoothing import (FADE, SOURCE_FILES as SWEEP_SOURCES,
        array_hash, json_clean, smooth_observation, pointwise_exact_bank,
        exact_refit, all_row_residual)
except ImportError:
    from _repro_common import _config_for, matched_errors
    from _revision_io import (OUTPUT_ROOT, output_directory, check_environment,
        read_checkpoint, write_checkpoint, write_json, write_csv)
    from revision_smoothing import (FADE, SOURCE_FILES as SWEEP_SOURCES,
        array_hash, json_clean, smooth_observation, pointwise_exact_bank,
        exact_refit, all_row_residual)

SEEDS = tuple(range(100, 120))
ARMS = ("weak_raw", "strong_gaussian4")
METRICS = ("e_alpha", "e_beta_max", "e_xi_max", "e_xi_l2")
SOURCE_FILES = tuple(dict.fromkeys((*SWEEP_SOURCES,
    "reproduce/revision_smoothing_confirmation.py", "reproduce/_revision_io.py",
    "fractional_weak_form.py", "regfracdiff.py", "selected_fde_io.py",
    "branch_validation.py", "identity_ambiguity.py")))
PROTOCOL = {
    "schema": "paired-smoothing-confirmation-v1",
    "benchmark": FADE, "noise_percent": 10.0, "seeds": list(SEEDS),
    "arms": list(ARMS), "n_fits": 40, "workers": 1,
    "observations": "one fixed FADE trajectory; twenty new independent noise realizations; paired arms share each realization",
    "noise": "observed=clean*(1+0.10*Uniform[-1,1]); np.random.default_rng(seed)",
    "strong_filter": "Gaussian sigma=(4,4) grid intervals; nearest time and periodic space",
    "weak_filter": "none; existing paper weak-test windows unchanged",
    "choice": "Gaussian4 frozen after the earlier 0--6/NLM sweep and before these new seeds; no new tuning; earlier seeds0--4 excluded",
    "search": "same paper config and seed per pair; maxiter24,popsize7,cmax4; existing bounds,powers,stopping,elbow margin; no order polishing",
    "final_refit": "both libraries: exact selected-order operators, all finite rows, normalized ridge0.001; support and orders unchanged",
    "primary_estimand": "mean paired difference strong_gaussian4 minus weak_raw in e_xi_max, conditional on both arms recovering support/powers",
    "primary_interval": "two-sided paired-t 95% CI over qualifying seed differences; df=n_pairs-1; no interval for fewer than2 pairs",
    "secondary_errors": "e_alpha,e_beta_max,e_xi_l2; descriptive paired mean and sample SD on the same qualifying pairs; no additional intervals",
    "recovery": "all20 seeds retained in support, branch and complete counts; Wilson95%; complete requires correct branch/identity labels and absolute order errors<=0.15, no coefficient cutoff",
    "failure_handling": "support failures remain in counts and per-run models; no zero imputation; execution errors halt instead of silently removing a seed",
    "pooling": "do not pool these20 seeds with the earlier5 in the primary confirmation",
    "scope": "conditional single-trajectory comparison; widths and weak windows are not tuned; no claim of optimal denoising or general superiority",
}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(json_clean(value), sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def configuration(seed):
    data, cfg, truth = _config_for(FADE, 10., seed, False, weak=True)
    cfg = dataclasses.replace(cfg, noise_percent=0., exact_order_polish=False,
        exact_order_refit=False, smooth_sigma_t=0., smooth_sigma_x=0.)
    return data, cfg, truth


def environment():
    data, cfg, _ = configuration(SEEDS[0])
    return {"protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")},
        "source_sha256": source_hashes(), "config_at_seed100": config_to_dict(cfg),
        "config_seed_rule": "replace seed100 by each declared seed, identically in both arms",
        "clean_sha256": array_hash(data.U), "t_sha256": array_hash(data.t),
        "x_sha256": array_hash(data.x), "shape": list(data.U.shape),
        "dt": data.dt, "dx": data.dx}


def freeze_protocol(out, manifest, has_records):
    """Refuse changed settings/sources and preserve an immutable pre-run snapshot."""
    check_environment(out/"manifest.json", json_clean(manifest), has_records)
    protocol_path = out/"protocol_frozen.json"
    if protocol_path.exists():
        stored = json.loads(protocol_path.read_text())
        if stored["protocol"] != PROTOCOL or stored["protocol_sha256"] != canonical_hash(PROTOCOL):
            raise ValueError("frozen protocol differs; use a fresh output directory")
    elif has_records:
        raise ValueError("completed runs lack a frozen pre-run protocol")
    else:
        write_json(protocol_path, {"frozen_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": canonical_hash(PROTOCOL), "protocol": PROTOCOL,
            "runs_present_at_freeze": 0})
    root = Path(__file__).resolve().parents[1]
    for name, digest in manifest["source_sha256"].items():
        target = out/"source_snapshot"/name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"source snapshot differs: {name}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/name, target)
    return canonical_hash(PROTOCOL)


def prepare_inputs(data, seed, directory):
    """Create one observation and the two fixed, explicitly different inputs."""
    clean = np.asarray(data.U, dtype=float)
    observed = add_multiplicative_uniform_noise(clean, 10., seed)
    filtered, metadata = smooth_observation(observed, "gaussian4")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/f"seed{seed}.npz"
    arrays = dict(clean=clean, observed=observed, weak_input=observed.copy(),
        strong_input=filtered, t=data.t, x=data.x)
    if path.exists():
        with np.load(path) as previous:
            if set(previous.files) != set(arrays) or any(
                not np.array_equal(previous[key], value) for key, value in arrays.items()):
                raise ValueError(f"saved input differs: {path}")
    else:
        temporary = path.with_suffix(".partial.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    return arrays, metadata, path.name


def run_seed(seed, input_dir, protocol_hash):
    data, cfg, truth = configuration(seed)
    arrays, filter_metadata, input_file = prepare_inputs(data, seed, input_dir)
    rows = []
    for arm in ARMS:
        weak = arm == "weak_raw"
        values = arrays["weak_input" if weak else "strong_input"]
        observed_data = dataclasses.replace(data, U=values)
        started = time.perf_counter()
        if weak:
            bank = build_weak_candidate_library(observed_data, cfg, test_budget="paper", verbose=False)
            problem = build_best_subset_pareto_problem(bank, cfg)
            summary = run_best_subset_pareto_de(problem, cfg, data=observed_data,
                verbose=False, export_selected_fde=False)
            direct_bank = bank
        else:
            summary = run_pareto_discovery(observed_data, cfg, verbose=False, export_selected_fde=False)
            bank = FractionalFeatureBank(observed_data, cfg)
            bank.precompute(verbose=False)
            direct_bank = pointwise_exact_bank(observed_data, cfg, summary["selected"])
        selected = copy.deepcopy(summary["selected"])
        selection_fit, selection_rows = all_row_residual(bank, selected, exact=False)
        final = exact_refit(direct_bank, selected, cfg.ridge)
        final_fit, final_rows = all_row_residual(direct_bank, final, exact=True)
        if not np.isclose(final_fit, final["full_data_rel_l2"], rtol=1e-10, atol=1e-12):
            raise RuntimeError("exact refit residual failed independent recomputation")
        if selection_rows != final_rows:
            raise RuntimeError("the final refit changed the valid row count")
        for key in ("alpha", "alpha_mode", "p_tuple", "beta_tuple", "val_rel_mse", "train_rel_mse"):
            if selected[key] != final[key]:
                raise RuntimeError(f"final coefficient refit changed selection field {key}")
        metrics = matched_errors(FADE, final, truth)
        row = json_clean({"seed": seed, "arm": arm, "status": "completed",
            "protocol_sha256": protocol_hash,
            "clean_sha256": array_hash(arrays["clean"]),
            "observed_sha256": array_hash(arrays["observed"]),
            "input_sha256": array_hash(values), "input_file": input_file,
            "preprocessing": {"effective_method":"none"} if weak else filter_metadata,
            "selection": selected, "selection_metrics": matched_errors(FADE, selected, truth),
            "selection_all_row_interpolated_rel_l2": selection_fit,
            "final": final, "final_metrics": metrics,
            "final_all_row_exact_rel_l2": final_fit,
            "selection_rows": selection_rows, "final_rows": final_rows,
            "runtime_seconds": time.perf_counter()-started, "summary": summary})
        rows.append(row)
        print(f"seed={seed} {arm}: support={metrics['support_power_ok']} "
            f"complete={metrics['operator_structure_ok']} e_xi_max={metrics['e_xi_max']:.6g} "
            f"seconds={time.perf_counter()-started:.1f}", flush=True)
    return rows


def wilson_interval(k, n):
    if not (0 <= k <= n) or n == 0:
        raise ValueError("Wilson counts require 0 <= k <= n and n > 0")
    z = float(norm.ppf(.975)); p = k/n; den = 1+z*z/n
    center = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,center-half), min(1.,center+half)]


def describe(values):
    a = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(a)):
        raise ValueError("nonfinite errors cannot be silently excluded")
    return {"n": int(a.size), "mean": float(a.mean()) if a.size else None,
        "sample_sd": float(a.std(ddof=1)) if a.size > 1 else None}


def paired_interval(values):
    answer = describe(values)
    if answer["n"] < 2:
        return {**answer, "df": None, "t95_interval": None}
    df = answer["n"]-1
    half = float(student_t.ppf(.975,df)*answer["sample_sd"]/np.sqrt(answer["n"]))
    return {**answer, "df": df,
        "t95_interval": [answer["mean"]-half, answer["mean"]+half]}


def aggregate(rows):
    """Never treat identification failure as zero error or silently drop a pair."""
    lookup = {}
    for row in rows:
        key = (row["seed"], row["arm"])
        if key in lookup:
            raise ValueError(f"duplicate run {key}")
        if row["seed"] not in SEEDS or row["arm"] not in ARMS or row["status"] != "completed":
            raise ValueError(f"undeclared or incomplete run {key}")
        if row["protocol_sha256"] != canonical_hash(PROTOCOL):
            raise ValueError(f"run has a different frozen protocol: {key}")
        lookup[key] = row
    seeds = sorted({key[0] for key in lookup})
    if any(any((seed,arm) not in lookup for arm in ARMS) for seed in seeds):
        raise ValueError("aggregate requires complete pairs")
    arms = {}
    for arm in ARMS:
        group = [lookup[(seed,arm)] for seed in seeds]
        qualifying = [r for r in group if r["final_metrics"]["support_power_ok"]]
        info = {"n":len(group), "qualifying_seeds":[r["seed"] for r in qualifying],
            "support_failure_seeds":[r["seed"] for r in group if not r["final_metrics"]["support_power_ok"]],
            "complete_failure_seeds":[r["seed"] for r in group if not r["final_metrics"]["operator_structure_ok"]]}
        for metric, key in (("support","support_power_ok"),("complete","operator_structure_ok"),("branch","alpha_mode_ok")):
            k = sum(r["final_metrics"][key] for r in group)
            info[metric] = {"k":k,"n":len(group), "wilson95":wilson_interval(k,len(group)) if group else None}
        info["conditional_errors"] = {name:describe([r["final_metrics"][name] for r in qualifying]) for name in METRICS}
        info["all_run_fit"] = describe([r["final_all_row_exact_rel_l2"] for r in group])
        arms[arm] = info
    qualifying_pairs, excluded_pairs, differences = [], [], {name:[] for name in METRICS}
    for seed in seeds:
        weak, strong = (lookup[(seed,arm)] for arm in ARMS)
        if weak["observed_sha256"] != strong["observed_sha256"]:
            raise ValueError(f"paired arms have different observations at seed {seed}")
        if weak["protocol_sha256"] != strong["protocol_sha256"]:
            raise ValueError(f"paired arms have different protocols at seed {seed}")
        if weak["final_metrics"]["support_power_ok"] and strong["final_metrics"]["support_power_ok"]:
            qualifying_pairs.append(seed)
            for name in METRICS:
                differences[name].append(strong["final_metrics"][name]-weak["final_metrics"][name])
        else:
            excluded_pairs.append({"seed":seed,
                "weak_support":weak["final_metrics"]["support_power_ok"],
                "strong_support":strong["final_metrics"]["support_power_ok"]})
    paired = {"direction":"strong_gaussian4 minus weak_raw; positive favours raw weak",
        "n_total_pairs":len(seeds), "qualifying_seeds":qualifying_pairs,
        "excluded_pairs":excluded_pairs,
        "primary_e_xi_max":paired_interval(differences["e_xi_max"]),
        "secondary_errors":{name:describe(differences[name]) for name in METRICS if name != "e_xi_max"},
        "per_pair_differences":[{"seed":seed,**{name:differences[name][i] for name in METRICS}}
            for i,seed in enumerate(qualifying_pairs)],
        "e_xi_max_direction_counts":{"weak_lower":sum(d>0 for d in differences["e_xi_max"]),
            "strong_lower":sum(d<0 for d in differences["e_xi_max"]),
            "tied":sum(d==0 for d in differences["e_xi_max"])}}
    return {"protocol_sha256":canonical_hash(PROTOCOL), "n_fits":len(rows),
        "completed_seeds":seeds, "missing_seeds":[s for s in SEEDS if s not in seeds],
        "arms":arms, "paired":paired}


def flat_rows(rows):
    return [{"seed":r["seed"],"arm":r["arm"],"support":r["final_metrics"]["support_power_ok"],
        "complete":r["final_metrics"]["operator_structure_ok"],"branch":r["final_metrics"]["alpha_mode_ok"],
        **{key:r["final_metrics"][key] if r["final_metrics"]["support_power_ok"] else None for key in METRICS},
        "final_fit":r["final_all_row_exact_rel_l2"],"observed_sha256":r["observed_sha256"],
        "input_sha256":r["input_sha256"]} for r in rows]


def verify_archive(out, rows, manifest):
    summary = aggregate(rows)
    if summary["missing_seeds"] or len(rows)!=40:
        raise ValueError("confirmation is incomplete")
    root = Path(__file__).resolve().parents[1]
    for name,digest in manifest["source_sha256"].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"source changed during confirmation: {name}")
        if hashlib.sha256((out/"source_snapshot"/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"source snapshot changed: {name}")
    for r in rows:
        with np.load(out/"inputs"/r["input_file"]) as arrays:
            key="weak_input" if r["arm"]=="weak_raw" else "strong_input"
            if (r["clean_sha256"]!=manifest["clean_sha256"] or
                array_hash(arrays["t"])!=manifest["t_sha256"] or
                array_hash(arrays["x"])!=manifest["x_sha256"] or
                array_hash(arrays[key])!=r["input_sha256"] or
                array_hash(arrays["observed"])!=r["observed_sha256"] or
                array_hash(arrays["clean"])!=r["clean_sha256"]):
                raise ValueError(f"input hash mismatch at {r['seed']}")
    return {"n_fits":40,"n_pairs":20,"source_files_verified":len(manifest["source_sha256"]),
        "input_array_hashes_verified":120,"primary_qualifying_pairs":len(summary["paired"]["qualifying_seeds"]),
        "sources_unchanged":True,"all_required_seeds_present":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUTPUT_ROOT/"revision_smoothing_confirmation")
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    if any(os.environ.get(k)!="1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS")):
        parser.error("set OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1")
    with output_directory(args.out):
        checkpoint=args.out/"runs.jsonl"
        records=read_checkpoint(checkpoint,lambda r:(r["seed"],r["arm"]))
        manifest=environment()
        protocol_hash=freeze_protocol(args.out,manifest,bool(records))
        aggregate(list(records.values()))  # reject undeclared/incomplete checkpoints
        if args.prepare_only:
            print(f"Protocol frozen before fitting: {args.out/'protocol_frozen.json'}",flush=True)
            return
        for seed in SEEDS:
            if all((seed,arm) in records for arm in ARMS):
                continue
            for row in run_seed(seed,args.out/"inputs",protocol_hash):
                records[(seed,row["arm"])]=row
            write_checkpoint(checkpoint,records)
            write_json(args.out/"aggregate.json",aggregate(list(records.values())))
        rows=list(records.values())
        write_json(args.out/"verification.json",verify_archive(args.out,rows,manifest))
        write_csv(args.out/"per_run.csv",flat_rows(rows))
        write_json(args.out/"aggregate.json",aggregate(rows))
        print(f"Completed40 fits and20 paired seeds: {args.out}",flush=True)


if __name__=="__main__":
    main()
