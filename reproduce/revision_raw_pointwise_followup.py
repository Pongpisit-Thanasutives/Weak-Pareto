"""Fit the raw pointwise comparator to the twenty archived FADE observations.

Use the original confirmation's frozen modules and per-seed configuration. A
separate follow-up archive retains the original two-arm protocol and estimates.
Run as a standalone command in a fresh Python process (see the protocol).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / 'reproduce' / 'reference_results'
PARENT = REFERENCES / 'revision_smoothing_confirmation'
SNAPSHOT = PARENT / 'source_snapshot'
# Import the archived numerical implementation, including its reproduction helpers.
sys.path[:0] = [str(SNAPSHOT), str(SNAPSHOT / 'reproduce')]

import numpy as np
import scipy
from dataset_configs import DATASET_TRUTH_SPECS
from fpde_datasets import GridDataset
from pareto_fde_discovery import DiscoveryConfig, FractionalFeatureBank, run_pareto_discovery
from _repro_common import matched_errors
from _revision_io import (check_environment, output_directory, read_checkpoint,
                          write_checkpoint, write_csv, write_json)
from revision_smoothing import (FADE, all_row_residual, array_hash, exact_refit,
                                json_clean, pointwise_exact_bank)
from revision_smoothing_confirmation import (METRICS, SEEDS, describe, flat_rows,
                                             wilson_interval)

ARM = 'strong_raw'
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_parent_records():
    return {r['seed']: r for line in (PARENT / 'runs.jsonl').read_text().splitlines()
            if (r := json.loads(line))['arm'] == 'strong_gaussian4'}


def fit_seed(seed):
    """Repeat the smoothed-pointwise search and exact refit on raw observations."""
    parent = get_parent_records()[seed]
    settings = parent['summary']['config']
    cfg = DiscoveryConfig(**settings)
    path = PARENT / 'inputs' / parent['input_file']
    with np.load(path) as archive:
        observed = archive['observed']
        digest = array_hash(observed)
        if digest != parent['observed_sha256'] or not np.array_equal(observed, archive['weak_input']):
            raise ValueError(f'Unpaired observation for seed {seed}')
        data = GridDataset(U=observed, t=archive['t'], x=archive['x'],
                           name=parent['summary']['dataset'], truth=parent['summary']['truth'])
    started = time.perf_counter()
    summary = run_pareto_discovery(data, cfg, verbose=False, export_selected_fde=False)
    if summary['config'] != settings:
        raise ValueError(f'Pointwise search configuration changed for seed {seed}')
    selected = summary['selected']
    bank = FractionalFeatureBank(data, cfg)
    bank.precompute(verbose=False)
    before, n_select = all_row_residual(bank, selected, exact=False)
    direct = pointwise_exact_bank(data, cfg, selected)
    final = exact_refit(direct, selected, cfg.ridge)
    after, n_final = all_row_residual(direct, final, exact=True)
    if n_select != n_final or not np.isclose(after, final['full_data_rel_l2'], rtol=1e-10, atol=1e-12):
        raise ValueError(f'Inconsistent final refit for seed {seed}')
    if any(selected[k] != final[k] for k in ('alpha', 'alpha_mode', 'p_tuple', 'beta_tuple',
                                               'val_rel_mse', 'train_rel_mse')):
        raise ValueError(f'Coefficient refit changed the selected structure for seed {seed}')
    truth = DATASET_TRUTH_SPECS[FADE]
    return json_clean(dict(seed=seed, arm=ARM, status='completed',
                           input_file=f'../revision_smoothing_confirmation/inputs/{path.name}',
                           input_file_sha256=file_hash(path), clean_sha256=parent['clean_sha256'],
                           observed_sha256=digest, input_sha256=digest,
                           preprocessing={'effective_method':'none'}, selection=selected,
                           selection_metrics=matched_errors(FADE, selected, truth),
                           selection_all_row_interpolated_rel_l2=before,
                           final=final, final_metrics=matched_errors(FADE, final, truth),
                           final_all_row_exact_rel_l2=after, selection_rows=n_select, final_rows=n_final,
                           runtime_seconds=time.perf_counter()-started, summary=summary))


def aggregate(records):
    rows = [records[seed] for seed in SEEDS]
    metrics = [r['final_metrics'] for r in rows]
    qualifying = [r for r in rows if r['final_metrics']['support_power_ok']]
    arm = dict(n=len(rows), qualifying_seeds=[r['seed'] for r in qualifying],
               conditional_errors={k: describe([r['final_metrics'][k] for r in qualifying]) for k in METRICS},
               all_run_fit=describe([r['final_all_row_exact_rel_l2'] for r in rows]))
    for label, key in [('support','support_power_ok'), ('branch','alpha_mode_ok'),
                       ('complete','operator_structure_ok')]:
        k = sum(m[key] for m in metrics)
        arm[label] = {'k': k, 'n': len(rows), 'wilson95': wilson_interval(k,len(rows))}
    return dict(n_fits=len(rows), completed_seeds=list(SEEDS), missing_seeds=[], arms={ARM:arm})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/revised/revision_raw_pointwise_followup')
    parser.add_argument('--workers', type=int, default=1, help='independent processes, each with one BLAS thread')
    args = parser.parse_args()
    if args.workers < 1 or args.workers > len(SEEDS):
        parser.error('workers must be between 1 and 20')
    if any(os.environ.get(k) != '1' for k in THREADS):
        parser.error('set OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1')
    if args.out.resolve().is_relative_to(REFERENCES):
        parser.error('choose an output directory outside the read-only reference archives')

    evidence = json.loads((PARENT / 'manifest.json').read_text())
    if np.__version__ != evidence['numpy'] or scipy.__version__ != evidence['scipy']:
        parser.error(f"use NumPy {evidence['numpy']} and SciPy {evidence['scipy']} from the original confirmation")
    # Verify the numerical source, the per-seed protocol records and the inputs before fitting.
    required = {'runs.jsonl', 'manifest.json', 'protocol_frozen.json'}
    required.update('source_snapshot/'+n for n in evidence['source_sha256'])
    required.update(f'inputs/seed{i}.npz' for i in SEEDS)
    sums = {relative: sha for sha, relative in (line.split('  ',1) for line in (PARENT/'SHA256SUMS').read_text().splitlines())}
    for item in required:
        if file_hash(PARENT/item) != sums[item]:
            raise ValueError(f'Original confirmation file differs from its archived digest: {item}')
    parents = get_parent_records()
    if set(parents) != set(SEEDS):
        raise ValueError('Expected all twenty original pointwise records')
    followup = dict(schema='raw-pointwise-followup-v1', label='additional raw pointwise comparator',
                    seeds=list(SEEDS), arm=ARM, input_key='observed', noise_percent=10,
                    source='revision_smoothing_confirmation/source_snapshot',
                    parent_protocol_sha256=evidence['protocol_sha256'],
                    parent_files_sha256={item:sums[item] for item in sorted(required)},
                    driver_sha256=file_hash(Path(__file__)),
                    search='Copy each original pointwise search configuration and seed',
                    refit='Exact selected orders, all valid rows, column-normalized ridge; no polishing',
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    threads={k:os.environ[k] for k in THREADS})
    with output_directory(args.out):
        checkpoint = args.out / 'runs.jsonl'
        records = read_checkpoint(checkpoint, lambda row: row['seed'])
        check_environment(args.out / 'manifest.json', followup, bool(records))
        if not set(records).issubset(SEEDS):
            raise ValueError('Checkpoint contains a seed outside the follow-up')
        for seed,row in records.items():
            if (row['arm'] != ARM or row['status'] != 'completed' or
                row['input_sha256'] != parents[seed]['observed_sha256'] or
                row['summary']['config'] != parents[seed]['summary']['config']):
                raise ValueError(f'Invalid checkpoint for seed {seed}')
        pending = [seed for seed in SEEDS if seed not in records]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(fit_seed,seed) for seed in pending]):
                row = future.result()
                records[row['seed']] = row
                write_checkpoint(checkpoint, records)
                print(f"seed {row['seed']}: {len(records)}/{len(SEEDS)} completed", flush=True)
        write_json(args.out / 'aggregate.json', aggregate(records))
        write_csv(args.out / 'per_run.csv', flat_rows([records[seed] for seed in SEEDS]))


if __name__ == '__main__':
    main()
