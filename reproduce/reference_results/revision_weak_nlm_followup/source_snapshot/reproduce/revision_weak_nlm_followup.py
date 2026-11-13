"""Frozen NLM--Weak follow-up on the twenty archived FADE observations.

This is a subsequent, exploratory comparison, not an alteration of the original
raw-weak/Gaussian-pointwise confirmation. NLM settings are copied unchanged from
the earlier matched sweep. No denoiser, bandwidth, seed or search setting is
selected from these results. Run in a fresh Python process from the project root::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
      python reproduce/revision_weak_nlm_followup.py --prepare-only
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
      python reproduce/revision_weak_nlm_followup.py --workers 4

Install requirements-denoising.txt first. All original numerical modules and
observations come from the confirmation archive; completed fits are resumable.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "reproduce" / "reference_results"
PARENT = REFERENCES / "revision_smoothing_confirmation"
SNAPSHOT = PARENT / "source_snapshot"
# Import exactly the numerical implementation used for both archived comparators.
sys.path[:0] = [str(SNAPSHOT), str(SNAPSHOT / "reproduce")]

import numpy as np
import scipy
from dataset_configs import DATASET_TRUTH_SPECS
from fpde_datasets import GridDataset
from pareto_fde_discovery import DiscoveryConfig
from weak_pareto_fde_discovery import (build_weak_candidate_library,
    build_best_subset_pareto_problem, run_best_subset_pareto_de)
from _repro_common import matched_errors
from _revision_io import (check_environment, output_directory, read_checkpoint,
    write_checkpoint, write_csv, write_json)
from revision_smoothing import (FADE, all_row_residual, array_hash, exact_refit,
    json_clean, smooth_observation)
from revision_smoothing_confirmation import (METRICS, SEEDS, canonical_hash,
    describe, flat_rows, paired_interval, wilson_interval)

ARM = "weak_nlm"
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
PROTOCOL = {
    "schema": "weak-nlm-followup-v1", "benchmark": FADE, "noise_percent": 10,
    "seeds": list(SEEDS), "arm": ARM, "n_new_fits": 20,
    "status": "subsequent exploratory follow-up; original confirmation unchanged",
    "observations": "the exact archived twenty FADE fields; no regeneration or additional noise",
    "selection": "one existing NLM configuration fixed before fitting; no tuning on these observations",
    "denoiser": {"method": "nlm", "backend": "scikit-image", "version": "0.25.2",
        "halo": 8, "boundary_time": "edge", "boundary_space": "periodic",
        "patch_size": 5, "patch_distance": 6, "fast_mode": True,
        "sigma_rule": "rho*sqrt(mean(observed**2)/(3*(1+rho**2/3)));rho=0.10",
        "sigma_factor": 1.0, "transform": "standardize",
        "h_rule": "max(0.6*sigma_scaled,0.03)", "clip_percentiles": [0, 100],
        "preserve_mean_after_crop": True, "fallback_permitted": False},
    "search": "copy each archived raw-weak configuration, seed and prescribed test windows; no order polishing",
    "refit": "exact selected orders on all finite rows; same column-normalized ridge; no structure changes",
    "comparators": ["weak_raw", "strong_gaussian4"],
    "comparators_reused": True,
    "recovery": "support, temporal branch and complete recovery over all twenty fields; same order tolerance0.15 and identity labels",
    "conditional_errors": "means/sample SD on support-correct fits; no failure imputation",
    "paired_errors": "comparator minus NLM weak, on support-correct pairs only; positive favours NLM weak",
    "uncertainty": "Wilson95% for recovery; exploratory paired-t95% for maximum relative coefficient error, separately for each comparator; no multiplicity adjustment",
    "failure_handling": "retain every identification failure; halt on execution errors; report all exclusions",
    "scope": "single trajectory with independent measurement noise; no claim of optimal denoising, consistency or general superiority",
}


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parent_records():
    rows = [json.loads(line) for line in (PARENT / "runs.jsonl").read_text().splitlines()]
    result = {(r["seed"], r["arm"]): r for r in rows}
    expected = {(s, a) for s in SEEDS for a in PROTOCOL["comparators"]}
    if len(rows) != 40 or set(result) != expected:
        raise ValueError("expected exactly the forty original paired records")
    return result


def verified_manifest():
    """Verify archived bytes before importing them into a new claim."""
    evidence = json.loads((PARENT / "manifest.json").read_text())
    versions = (np.__version__, scipy.__version__, importlib.metadata.version("scikit-image"))
    if versions != (evidence["numpy"], evidence["scipy"], PROTOCOL["denoiser"]["version"]):
        raise ValueError(f"use original NumPy/SciPy and declared scikit-image versions; got {versions}")
    sums = {relative: sha for sha, relative in (line.split("  ", 1)
        for line in (PARENT / "SHA256SUMS").read_text().splitlines())}
    required = {"runs.jsonl", "manifest.json", "protocol_frozen.json"}
    required.update("source_snapshot/" + n for n in evidence["source_sha256"])
    required.update(f"inputs/seed{s}.npz" for s in SEEDS)
    for name in required:
        if file_hash(PARENT / name) != sums[name]:
            raise ValueError(f"archived confirmation changed: {name}")
    parents = parent_records()
    for seed in SEEDS:
        a, b = (parents[(seed, arm)] for arm in PROTOCOL["comparators"])
        if a["observed_sha256"] != b["observed_sha256"]:
            raise ValueError(f"original comparators are not paired: {seed}")
    return dict(protocol=PROTOCOL, protocol_sha256=canonical_hash(PROTOCOL),
        parent_protocol_sha256=evidence["protocol_sha256"],
        parent_files_sha256={name: sums[name] for name in sorted(required)},
        numerical_source_sha256=evidence["source_sha256"],
        driver_sha256=file_hash(Path(__file__)), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, scikit_image=versions[2],
        threads={k: os.environ.get(k) for k in THREADS})


def freeze(out, manifest, has_records):
    check_environment(out / "manifest.json", manifest, has_records)
    target = out / "protocol_frozen.json"
    if target.exists():
        saved = json.loads(target.read_text())
        if saved["protocol_sha256"] != canonical_hash(PROTOCOL) or saved["protocol"] != PROTOCOL:
            raise ValueError("frozen protocol changed")
    elif has_records:
        raise ValueError("completed fits lack a pre-run protocol")
    else:
        write_json(target, dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
            protocol=PROTOCOL, protocol_sha256=canonical_hash(PROTOCOL), runs_present_at_freeze=0))
    sources = {name: SNAPSHOT / name for name in manifest["numerical_source_sha256"]}
    sources["reproduce/" + Path(__file__).name] = Path(__file__)
    for name, source in sources.items():
        destination = out / "source_snapshot" / name
        if destination.exists():
            if file_hash(destination) != file_hash(source):
                raise ValueError(f"source snapshot changed: {name}")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


def fit_seed(seed, out):
    parent = parent_records()[(seed, "weak_raw")]
    settings = parent["summary"]["config"]
    cfg = DiscoveryConfig(**settings)
    if cfg.noise_percent != 0 or cfg.smooth_sigma_t != 0 or cfg.smooth_sigma_x != 0 or cfg.exact_order_polish:
        raise ValueError("unexpected extra noise, Gaussian preprocessing or order polishing")
    source_path = PARENT / "inputs" / parent["input_file"]
    with np.load(source_path) as stored:
        arrays = {name: stored[name].copy() for name in ("observed", "t", "x")}
        if (array_hash(arrays["observed"]) != parent["observed_sha256"] or
                array_hash(stored["clean"]) != parent["clean_sha256"] or
                not np.array_equal(arrays["observed"], stored["weak_input"])):
            raise ValueError(f"unpaired input for seed {seed}")
    started = time.perf_counter()
    filtered, metadata = smooth_observation(arrays["observed"], "nlm")
    if metadata["effective_method"] != "nlm" or metadata["backend_version"] != "0.25.2":
        raise ValueError("NLM backend did not match declared protocol")
    arrays["weak_nlm_input"] = filtered
    input_dir = out / "inputs"
    input_dir.mkdir(exist_ok=True)
    input_file = input_dir / f"seed{seed}.npz"
    if input_file.exists():
        with np.load(input_file) as saved:
            if set(saved.files) != set(arrays) or any(not np.array_equal(saved[k], v) for k, v in arrays.items()):
                raise ValueError(f"NLM input differs on resume: {seed}")
    else:
        temporary = input_file.with_suffix(".partial.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(input_file)
    data = GridDataset(U=filtered, t=arrays["t"], x=arrays["x"],
        name=parent["summary"]["dataset"], truth=parent["summary"]["truth"])
    bank = build_weak_candidate_library(data, cfg, test_budget="paper", verbose=False)
    problem = build_best_subset_pareto_problem(bank, cfg)
    summary = run_best_subset_pareto_de(problem, cfg, data=data, verbose=False, export_selected_fde=False)
    if summary["config"] != settings:
        raise ValueError(f"weak search settings changed for seed {seed}")
    selected = copy.deepcopy(summary["selected"])
    before, n_before = all_row_residual(bank, selected, exact=False)
    final = exact_refit(bank, selected, cfg.ridge)
    after, n_after = all_row_residual(bank, final, exact=True)
    if n_before != n_after or not np.isclose(after, final["full_data_rel_l2"], rtol=1e-10, atol=1e-12):
        raise ValueError(f"inconsistent exact refit: {seed}")
    if any(selected[k] != final[k] for k in ("alpha", "alpha_mode", "p_tuple", "beta_tuple", "val_rel_mse", "train_rel_mse")):
        raise ValueError(f"coefficient refit changed selected structure: {seed}")
    truth = DATASET_TRUTH_SPECS[FADE]
    return json_clean(dict(seed=seed, arm=ARM, status="completed",
        protocol_sha256=canonical_hash(PROTOCOL), input_file=input_file.name,
        parent_input_file=f"../revision_smoothing_confirmation/inputs/{source_path.name}",
        parent_input_file_sha256=file_hash(source_path), clean_sha256=parent["clean_sha256"],
        observed_sha256=array_hash(arrays["observed"]), input_sha256=array_hash(filtered),
        preprocessing=metadata, selection=selected, selection_metrics=matched_errors(FADE, selected, truth),
        selection_all_row_interpolated_rel_l2=before, final=final,
        final_metrics=matched_errors(FADE, final, truth), final_all_row_exact_rel_l2=after,
        selection_rows=n_before, final_rows=n_after, runtime_seconds=time.perf_counter()-started, summary=summary))


def validate_records(records, parents):
    if not set(records).issubset(SEEDS):
        raise ValueError("checkpoint contains undeclared seeds")
    for seed, row in records.items():
        parent = parents[(seed, "weak_raw")]
        if (row["arm"] != ARM or row["status"] != "completed" or
                row["protocol_sha256"] != canonical_hash(PROTOCOL) or
                row["observed_sha256"] != parent["observed_sha256"] or
                row["summary"]["config"] != parent["summary"]["config"] or
                row["preprocessing"]["effective_method"] != "nlm"):
            raise ValueError(f"invalid checkpoint for seed {seed}")


def aggregate(records, parents):
    validate_records(records, parents)
    seeds = sorted(records)
    rows = [records[s] for s in seeds]
    qualifying = [r for r in rows if r["final_metrics"]["support_power_ok"]]
    arm = dict(n=len(rows), qualifying_seeds=[r["seed"] for r in qualifying],
        support_failure_seeds=[r["seed"] for r in rows if not r["final_metrics"]["support_power_ok"]],
        complete_failure_seeds=[r["seed"] for r in rows if not r["final_metrics"]["operator_structure_ok"]],
        conditional_errors={k: describe([r["final_metrics"][k] for r in qualifying]) for k in METRICS},
        all_run_fit=describe([r["final_all_row_exact_rel_l2"] for r in rows]))
    for label, key in (("support", "support_power_ok"), ("branch", "alpha_mode_ok"), ("complete", "operator_structure_ok")):
        k = sum(r["final_metrics"][key] for r in rows)
        arm[label] = dict(k=k, n=len(rows), wilson95=wilson_interval(k, len(rows)) if rows else None)
    comparisons = {}
    for comparator in PROTOCOL["comparators"]:
        pairs, excluded, differences = [], [], {k: [] for k in METRICS}
        for seed in seeds:
            new, old = records[seed], parents[(seed, comparator)]
            if new["observed_sha256"] != old["observed_sha256"]:
                raise ValueError(f"comparison is unpaired: {seed}")
            if new["final_metrics"]["support_power_ok"] and old["final_metrics"]["support_power_ok"]:
                pairs.append(seed)
                for k in METRICS:
                    differences[k].append(old["final_metrics"][k] - new["final_metrics"][k])
            else:
                excluded.append(dict(seed=seed, weak_nlm_support=new["final_metrics"]["support_power_ok"],
                    comparator_support=old["final_metrics"]["support_power_ok"]))
        comparisons[comparator] = dict(direction=f"{comparator} minus weak_nlm; positive favours NLM weak",
            status="exploratory subsequent comparison; intervals not multiplicity-adjusted",
            n_total_pairs=len(seeds), qualifying_seeds=pairs, excluded_pairs=excluded,
            e_xi_max=paired_interval(differences["e_xi_max"]),
            secondary_errors={k: describe(v) for k, v in differences.items() if k != "e_xi_max"},
            e_xi_max_direction_counts=dict(nlm_lower=sum(d > 0 for d in differences["e_xi_max"]),
                comparator_lower=sum(d < 0 for d in differences["e_xi_max"]), tied=sum(d == 0 for d in differences["e_xi_max"])),
            per_pair_differences=[dict(seed=s, **{k: v[i] for k, v in differences.items()}) for i, s in enumerate(pairs)])
    return dict(protocol_sha256=canonical_hash(PROTOCOL), n_new_fits=len(rows), completed_seeds=seeds,
        missing_seeds=[s for s in SEEDS if s not in records], arms={ARM: arm}, paired=comparisons)


def verify_complete(out, records, manifest):
    if set(records) != set(SEEDS):
        raise ValueError("follow-up incomplete")
    if verified_manifest() != manifest:
        raise ValueError("source, protocol, environment or parent archive changed during fits")
    for name, digest in manifest["numerical_source_sha256"].items():
        if file_hash(out / "source_snapshot" / name) != digest:
            raise ValueError(f"source snapshot differs: {name}")
    if file_hash(out / "source_snapshot/reproduce" / Path(__file__).name) != manifest["driver_sha256"]:
        raise ValueError("driver snapshot differs")
    for seed, row in records.items():
        with np.load(out / "inputs" / row["input_file"]) as arrays:
            if array_hash(arrays["observed"]) != row["observed_sha256"] or array_hash(arrays["weak_nlm_input"]) != row["input_sha256"]:
                raise ValueError(f"input hash mismatch: {seed}")
            with np.load(PARENT / "inputs" / f"seed{seed}.npz") as original:
                if any(not np.array_equal(arrays[k], original[k]) for k in ("observed", "t", "x")):
                    raise ValueError(f"archived observations or grid changed: {seed}")
    return dict(n_new_fits=20, n_unique_observations=20, original_comparators_reused=40,
        protocol_frozen_before_fitting=True, all_observations_and_grids_match=True,
        parent_archive_unchanged=True, numerical_sources_unchanged=True, exact_refits_checked=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/revised/revision_weak_nlm_followup")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= len(SEEDS):
        parser.error("workers must be between1 and20")
    if any(os.environ.get(k) != "1" for k in THREADS):
        parser.error("set OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1")
    if args.out.resolve().is_relative_to(REFERENCES):
        parser.error("choose an output directory outside read-only reference archives")
    manifest = verified_manifest()
    parents = parent_records()
    with output_directory(args.out):
        checkpoint = args.out / "runs.jsonl"
        records = read_checkpoint(checkpoint, lambda r: r["seed"])
        freeze(args.out, manifest, bool(records))
        validate_records(records, parents)
        if args.prepare_only:
            print(f"Frozen before fitting: {args.out / 'protocol_frozen.json'}", flush=True)
            return
        pending = [s for s in SEEDS if s not in records]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(fit_seed, s, args.out) for s in pending]):
                row = future.result()
                records[row["seed"]] = row
                write_checkpoint(checkpoint, records)
                write_json(args.out / "aggregate.json", aggregate(records, parents))
                m = row["final_metrics"]
                print(f"seed={row['seed']} support={m['support_power_ok']} complete={m['operator_structure_ok']} "
                    f"e_xi_max={m['e_xi_max']:.6g} seconds={row['runtime_seconds']:.1f}; {len(records)}/20", flush=True)
        write_json(args.out / "verification.json", verify_complete(args.out, records, manifest))
        write_json(args.out / "aggregate.json", aggregate(records, parents))
        write_csv(args.out / "per_run.csv", flat_rows([records[s] for s in SEEDS]))
        print("Completed twenty NLM--Weak fits; original confirmation unchanged", flush=True)


if __name__ == "__main__":
    main()
