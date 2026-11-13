"""Refresh the Appendix E two-term Riesz comparison with independent noise.

Both settings receive the same once-noised field at each seed. The original
initial-field, split and search seeds, order grids, budgets and settings are
retained. Only the measurement stream changes. The ADE rows are copied from
their unchanged source table and identified by its SHA-256.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import dataclasses
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from fpde_datasets import add_multiplicative_uniform_noise
from pareto_fde_discovery import config_to_dict
from reproduce._repro_common import APPENDIX_ADJUSTMENTS, _config_for, matched_errors
from reproduce._revision_io import (
    OUTPUT_ROOT, REFERENCE_ROOT, check_environment, check_values,
    output_directory, write_csv, write_json,
)
from reproduce.revision_independent_noise import MEASUREMENT_NAMESPACE, measurement_seed
from reproduce.revision_riesz import field_hash, json_value
from weak_pareto_fde_discovery import run_weak_pareto_discovery

DATASET = 'synthetic_two_fractional_rhs'
NOISE_PERCENT = 10.
SETTINGS = ('default', 'adjusted')


def build_case(setting, seed):
    """Freeze an independently noised field and disable any second noise draw."""
    if setting not in SETTINGS:
        raise ValueError(f'Unknown two-term setting: {setting}')
    overrides = APPENDIX_ADJUSTMENTS[DATASET] if setting == 'adjusted' else None
    clean, cfg, truth = _config_for(DATASET, NOISE_PERCENT, seed, False,
                                    weak=True, overrides=overrides)
    noise_seed = measurement_seed(seed)
    observed = dataclasses.replace(
        clean, U=add_multiplicative_uniform_noise(clean.U, NOISE_PERCENT, noise_seed))
    cfg = dataclasses.replace(cfg, noise_percent=0.)
    metadata = dict(dataset=DATASET, setting=setting, seed=seed,
                    noise_percent=NOISE_PERCENT, measurement_seed=noise_seed,
                    measurement_namespace=MEASUREMENT_NAMESPACE,
                    clean_sha256=field_hash(clean.U), noisy_sha256=field_hash(observed.U),
                    grid=list(clean.U.shape), configuration=config_to_dict(cfg),
                    noise_application='once to the clean field; discovery noise_percent=0')
    return clean, observed, cfg, truth, metadata


def run_case(task):
    setting, seed, out = task
    _, observed, cfg, truth, metadata = build_case(setting, seed)
    path = out / 'runs' / f'{setting}_n10_s{seed:03d}.json'
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing.get(key) != json_value(value) for key, value in metadata.items()):
            raise ValueError(f'Cached inputs differ in {path}; use a fresh output directory')
        return path.name
    result = run_weak_pareto_discovery(observed, cfg, test_budget='paper',
                                       verbose=False, export_selected_fde=False)
    selected = result['selected']
    record = dict(**metadata, selected=selected,
                  metrics=matched_errors(DATASET, selected, truth),
                  best_by_c=result['best_by_c'], auto_stop=result['auto_stop'])
    write_json(path, json_value(record))
    print(f"{setting}, seed {seed}: support={record['metrics']['support_power_ok']}, "
          f"complete={record['metrics']['operator_structure_ok']}", flush=True)
    return path.name


def summarize(out, seeds):
    source = REFERENCE_ROOT / 'branch_aware_campaign' / 'main' / 'table_appendix.csv'
    with source.open() as stream:
        legacy = list(csv.DictReader(stream))
    rows = [row for row in legacy if row['benchmark'] == 'ADE']
    if len(rows) != 2:
        raise ValueError('Expected the two unchanged ADE rows in the source table')
    provenance = dict(ade_source=str(source.relative_to(REFERENCE_ROOT)),
                      ade_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      ade_rows_unchanged=rows)
    write_json(out / 'ade_provenance.json', provenance)
    records = []
    for setting in SETTINGS:
        group = [json.loads((out / 'runs' / f'{setting}_n10_s{seed:03d}.json').read_text())
                 for seed in seeds]
        records.extend(group)
        matched = [record for record in group if record['metrics']['support_power_ok']]
        row = dict(benchmark='Two-term Riesz', regime=setting,
                   setting='default' if setting == 'default' else r'$p\in\{0\}$, AIC-type',
                   noise_percent=NOISE_PERCENT, n_seeds=len(group),
                   support_power_recovery=len(matched),
                   operator_structure_recovery=sum(r['metrics']['operator_structure_ok'] for r in group))
        for key in ('e_alpha', 'e_beta_max', 'e_xi_max', 'e_xi_l2', 'full_data_rel_l2'):
            values = ([record['selected'][key] for record in group]
                      if key == 'full_data_rel_l2' else [record['metrics'][key] for record in matched])
            row[key] = float(np.mean(values)) if values else None
            row[key + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        rows.append(row)
    for seed in seeds:
        pair = [record for record in records if record['seed'] == seed]
        if len(pair) != 2 or pair[0]['noisy_sha256'] != pair[1]['noisy_sha256']:
            raise ValueError(f'The paired settings have different observations at seed {seed}')
    write_csv(out / 'table_appendix.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT_ROOT / 'primary_two_term_riesz')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(5)))
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    check_values(parser, args, 'seeds')
    if args.workers < 1:
        parser.error('workers must be positive')
    with output_directory(args.out):
        (args.out / 'runs').mkdir(exist_ok=True)
        environment = dict(schema_version=1, python=platform.python_version(),
                           numpy=np.__version__, scipy=scipy.__version__,
                           measurement_namespace=MEASUREMENT_NAMESPACE,
                           dataset=DATASET, noise_percent=NOISE_PERCENT,
                           settings=list(SETTINGS), DE_popsize=7, DE_maxiter=24)
        check_environment(args.out / 'environment.json', environment,
                          any((args.out / 'runs').glob('*.json')))
        jobs = [(setting, seed, args.out) for seed in args.seeds for setting in SETTINGS]
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(run_case, jobs))
        summarize(args.out, args.seeds)


if __name__ == '__main__':
    main()
