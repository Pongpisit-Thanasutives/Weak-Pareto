"""Verify the full elbow-margin sensitivity and noisy fitted-order diagnostic.

Run from Supplementary_Code with PYTHONPATH=. and one BLAS thread. The data,
paper-budget optimizer, split, pruning and exact refit are those of the main
benchmarks. The three margins change only stopping and selection, so a
fixed seed/power/size fit can be reused across margins on the same data.
"""
import argparse
import copy
import csv
import dataclasses
import functools
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from _repro_common import _config_for, matched_errors, NICE_NAME
from run_elbow_margin_sensitivity import MARGINS, RD_SPACE
from run_local_order_identifiability import _orthogonal_projector_action
from reproduce._revision_io import (
    OUTPUT_ROOT, REFERENCE_ROOT, check_environment, check_values, output_directory,
    read_checkpoint, write_checkpoint, write_csv,
)
from weak_pareto_fde_discovery import (
    build_best_subset_pareto_problem, build_weak_candidate_library, run_best_subset_pareto_de,
)

DATASETS = ('paper_FADE_tsfade_fft', 'synthetic_fractional_burgers',
            RD_SPACE, 'synthetic_time_space_fractional_RD')
NOISE = 10.0


def selected_sensitivity(bank, selected):
    """Profile the highest positive-order selected linear term on the fitted support."""
    p, b = list(selected['p_tuple']), list(selected['beta_tuple'])
    eligible = [j for j in range(len(b)) if p[j] == 0 and b[j] > 0]
    if not eligible:
        return {'term_index': None, 'selected_beta': None, 'sensitivity': None,
                'derivative_scheme': 'term absent'}
    j = max(eligible, key=b.__getitem__)
    alpha, mode = selected['alpha'], selected['alpha_mode']
    X = bank.library_exact(alpha, p, b, alpha_mode=mode)
    step = 1.e-4
    lo = list(b); hi = list(b)
    lo[j] = max(min(x for x in bank.beta_grid if x > 0), b[j] - step)
    hi[j] = min(max(bank.beta_grid), b[j] + step)
    left = bank.library_exact(alpha, p, lo, alpha_mode=mode)[:, j]
    right = bank.library_exact(alpha, p, hi, alpha_mode=mode)[:, j]
    derivative = (right - left) / (hi[j] - lo[j])
    residual = derivative - _orthogonal_projector_action(X, derivative)
    sensitivity = np.linalg.norm(residual) / np.linalg.norm(X[:, j])
    return {'term_index': j, 'selected_beta': b[j], 'sensitivity': float(sensitivity),
            'derivative_scheme': 'central' if np.isclose(hi[j]-lo[j], 2*step) else 'boundary'}


def archive_space_rd(seed, bank):
    src = REFERENCE_ROOT/'elbow_margin_sensitivity'/'rd_space_full_selector_10pct.csv'
    with src.open() as stream:
        rows = [r for r in csv.DictReader(stream) if int(r['seed']) == seed]
    if len(rows) != len(MARGINS) or {float(r['margin']) for r in rows} != set(MARGINS):
        raise RuntimeError('Expected all three margins in the original space-RD archive')
    out = []
    for r in rows:
        model = {'p_tuple': json.loads(r['selected_p_tuple']),
                 'beta_tuple': json.loads(r['selected_beta_tuple']),
                 'alpha': float(r['selected_alpha']), 'alpha_mode': r['selected_alpha_mode']}
        row = dict(dataset=RD_SPACE, seed=seed, margin=float(r['margin']),
                   support_recovery=(r['support_power_ok'] == 'True'),
                   complete_recovery=(r['operator_structure_ok'] == 'True'),
                   source='archived full selector', stop_reason=r['stop_reason'], **model)
        if row['margin'] == 0.15:
            row.update(selected_sensitivity(bank, model))
        out.append(row)
    return out


def run_case(name, seed, rerun_space_rd):
    data, cfg, truth = _config_for(name, NOISE, seed, False, weak=True)
    bank = build_weak_candidate_library(data, cfg, test_budget='paper', verbose=False)
    if name == RD_SPACE and seed in range(5) and not rerun_space_rd:
        return archive_space_rd(seed, bank)

    problem = build_best_subset_pareto_problem(bank, cfg)
    optimizer = problem.optimizer
    original = optimizer.optimize_fixed_pattern

    @functools.lru_cache(maxsize=None)
    def fixed_fit(p, seed):
        return original(p, seed=seed)

    def fit_copy(p, *, seed):
        return copy.deepcopy(fixed_fit(tuple(p), seed))
    optimizer.optimize_fixed_pattern = fit_copy
    out = []
    for margin in MARGINS:
        cfg_m = dataclasses.replace(cfg, two_point_elbow_margin=margin)
        summary = run_best_subset_pareto_de(problem, cfg_m, data=data, verbose=False,
                                            export_selected_fde=False)
        selected = summary['selected']
        m = matched_errors(name, selected, truth)
        row = dict(dataset=name, seed=seed, margin=margin,
                   support_recovery=m['support_power_ok'],
                   complete_recovery=m['operator_structure_ok'],
                   source='full selector', stop_reason=summary['auto_stop']['reason'],
                   alpha=selected['alpha'], alpha_mode=selected['alpha_mode'],
                   p_tuple=selected['p_tuple'], beta_tuple=selected['beta_tuple'],
                   coefficients=selected['coefficients'])
        if margin == 0.15:
            row.update(selected_sensitivity(bank, selected))
        out.append(row)
    return out


def write_summary(outdir, rows):
    summary = []
    for name in DATASETS:
        for margin in MARGINS:
            g = [r for r in rows if r['dataset'] == name and r['margin'] == margin]
            if not g:
                continue
            s = [r['sensitivity'] for r in g if r.get('sensitivity') is not None]
            summary.append(dict(benchmark=NICE_NAME[name], margin=margin, n=len(g),
                                n_support=sum(r['support_recovery'] for r in g),
                                n_complete=sum(r['complete_recovery'] for r in g),
                                n_fitted_sensitivity=len(s) if margin == 0.15 else '',
                                sensitivity_median=np.median(s) if s else '',
                                sensitivity_min=min(s) if s else '', sensitivity_max=max(s) if s else ''))
    write_csv(outdir/'summary.csv', summary)


def row_key(row):
    return row['dataset'], row['seed'], row['margin']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=OUTPUT_ROOT/'selector')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(5)))
    parser.add_argument('--datasets', choices=DATASETS, nargs='+', default=list(DATASETS))
    parser.add_argument('--rerun-space-rd', action='store_true')
    args = parser.parse_args()
    check_values(parser, args, 'seeds', 'datasets')
    with output_directory(args.outdir):
        run(args)


def run(args):
    source = args.outdir/'per_seed.jsonl'
    meta = {'noise_percent': NOISE, 'margins': MARGINS, 'sensitivity_margin': 0.15,
            'numpy': np.__version__, 'scipy': scipy.__version__, 'python': platform.python_version(),
            'selection': 'publication-budget, complete selector including stopping, pruning and polish',
            'plugin': 'highest strictly positive-order linear term on selected noisy full-data design'}
    check_environment(args.outdir/'protocol.json', meta, source.exists())
    records = read_checkpoint(source, row_key)
    requested = []
    for name in args.datasets:
        for seed in args.seeds:
            keys = [(name, seed, margin) for margin in MARGINS]
            requested.extend(keys)
            if all(key in records for key in keys):
                from_archive = any(records[key]['source'] == 'archived full selector' for key in keys)
                if not (name == RD_SPACE and args.rerun_space_rd and from_archive):
                    continue
            t0 = time.perf_counter()
            rows = run_case(name, seed, args.rerun_space_rd)
            if len(rows) != len(keys) or set(map(row_key, rows)) != set(keys):
                raise ValueError(f'Incomplete or mismatched selector result for {name}, seed {seed}')
            records.update((row_key(row), row) for row in rows)
            write_checkpoint(source, records)
            print(f'{name} seed={seed}, three margins in {time.perf_counter()-t0:.1f}s', flush=True)
    write_summary(args.outdir, [records[key] for key in requested])



if __name__ == '__main__':
    main()
