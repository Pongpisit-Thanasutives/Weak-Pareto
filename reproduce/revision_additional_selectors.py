"""Controlled supplementary order-grid, stability and family-selection trials.

Run from Supplementary_Code, with one BLAS thread:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python \
        reproduce/revision_additional_selectors.py --stage all
Each run is checkpointed; use a fresh output directory after a protocol change.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
from pathlib import Path
import time
import numpy as np
import scipy

from branch_validation import CalibrationTrajectory, predict_periodic_linear, field_relative_error
from fpde_datasets import add_multiplicative_uniform_noise
from pareto_fde_discovery import PDEModel, config_to_dict
from reproduce._repro_common import _config_for, matched_errors
from reproduce._revision_io import OUTPUT_ROOT, check_environment, output_directory, write_json, write_csv
from reproduce.revision_independent_noise import measurement_seed
from supplementary_selectors import (ExhaustiveTwoTermGridOptimizer, stability_consensus,
                                     select_family_by_calibration)
from weak_pareto_fde_discovery import (WeakFractionalFeatureBank, _base_weak_widths,
    build_best_subset_pareto_problem, run_best_subset_pareto_de, refit_selected_exact)

FADE = "paper_FADE_tsfade_fft"
RIESZ = "synthetic_space_fractional_RD"
WIDTHS = (0.8, 1.0, 1.2)
REPLICAS = (0, 1)
CALIBRATION_MODES = ((0, .6, 0.), (2, .32, -.18), (4, .75, -.55), (7, .65, .8), (11, .24, .3))


def safe(value):
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype='<f8').tobytes()).hexdigest()


def restore(record):
    keys = {f.name for f in dataclasses.fields(PDEModel)}
    args = {k: v for k, v in record.items() if k in keys}
    args['p_tuple'], args['beta_tuple'] = tuple(args['p_tuple']), tuple(args['beta_tuple'])
    args['coefficients'] = np.asarray(args['coefficients'])
    return PDEModel(**args)


def observed_inputs(name, noise, seed):
    data, cfg, truth = _config_for(name, noise, seed, False, weak=True)
    mseed = measurement_seed(seed) if name == RIESZ else seed
    observed = add_multiplicative_uniform_noise(data.U, noise, mseed)
    return dataclasses.replace(data, U=observed), dataclasses.replace(cfg, noise_percent=0.), truth, mseed


def make_bank(data, cfg, width=1., family=None):
    wt, wx = _base_weak_widths(data, 'paper')
    bank = WeakFractionalFeatureBank(data, cfg, test_budget='paper',
                                    time_width=width*wt, space_width=width*wx, space_kind=family)
    bank.precompute(verbose=False)
    return bank


def fit(bank, cfg, *, exhaustive=False):
    problem = build_best_subset_pareto_problem(bank, cfg)
    if exhaustive:
        problem.optimizer = ExhaustiveTwoTermGridOptimizer(bank, problem.train_idx, problem.val_idx, cfg)
    result = run_best_subset_pareto_de(problem, cfg, verbose=False, export_selected_fde=False)
    return result, getattr(problem.optimizer, 'evaluated_subsets', None)


def cached_run(out, key, payload, operation):
    path = out / (key + '.json')
    if path.exists():
        value = json.loads(path.read_text())
        if value['protocol'] != safe(payload):
            raise ValueError(f'Cached protocol differs: {path}')
        return value
    start = time.perf_counter()
    value = dict(protocol=safe(payload), **safe(operation()), runtime_seconds=time.perf_counter()-start)
    write_json(path, value)
    print(key, 'seconds', round(value['runtime_seconds'], 2), flush=True)
    return value


def grid_run(out, seed):
    data, cfg, truth, mseed = observed_inputs(FADE, 10., seed)
    cfg = dataclasses.replace(cfg, cmax=2, auto_stop=False, exact_order_polish=False)
    rows = []
    for method in ('continuous', 'exhaustive_grid'):
        protocol = dict(stage='grid', method=method, seed=seed, config=config_to_dict(cfg),
                        observed_sha256=digest(data.U), measurement_seed=mseed,
                        spatial_anchors=[1., 2.], cap=2)
        def operation():
            bank = make_bank(data, cfg)
            result, n = fit(bank, cfg, exhaustive=method=='exhaustive_grid')
            return dict(selected=result['selected'], best_by_c=result['best_by_c'],
                        metrics=matched_errors(FADE, result['selected'], truth), evaluated_subsets=n)
        rows.append(cached_run(out, f'grid_{method}_s{seed:03}', protocol, operation))
    return rows


def stability_run(out, name, seed):
    data, cfg, truth, mseed = observed_inputs(name, 10., seed)
    stem = 'fade' if name == FADE else 'riesz'
    rows = []
    for width in WIDTHS:
        for replica in REPLICAS:
            replica_cfg = dataclasses.replace(cfg, seed=seed+10007*replica)
            protocol = dict(stage='stability_fold', system=stem, seed=seed, width=width, replica=replica,
                            config=config_to_dict(replica_cfg), observed_sha256=digest(data.U), measurement_seed=mseed)
            def operation():
                bank = make_bank(data, replica_cfg, width)
                assert digest(bank.U) == digest(data.U), 'Noise changed across replicas'
                result, _ = fit(bank, replica_cfg)
                return dict(selected=result['selected'], metrics=matched_errors(name, result['selected'], truth))
            rows.append(cached_run(out, f'stability_{stem}_s{seed:03}_w{width:g}_r{replica}', protocol, operation))
    protocol = dict(stage='stability_consensus', system=stem, seed=seed,
                    observed_sha256=digest(data.U), measurement_seed=mseed, widths=list(WIDTHS), replicas=list(REPLICAS),
                    rule='modal (powers, branch, identity flags); ties fewer terms then median validation; median orders; exact full-row coefficient refit')
    def operation():
        template, alpha, betas, votes = stability_consensus([restore(r['selected']) for r in rows])
        bank = make_bank(data, cfg)
        problem = build_best_subset_pareto_problem(bank, cfg)
        model = problem.optimizer.evaluate(alpha, template.p_tuple, betas, alpha_mode=template.alpha_mode)
        model, _ = refit_selected_exact(bank, model, ridge=cfg.ridge)
        model = model.to_dict()
        base = next(r for r in rows if r['protocol']['width']==1. and r['protocol']['replica']==0)
        return dict(selected=model, metrics=matched_errors(name, model, truth), votes=votes,
                    baseline=base, fold_runtime_seconds=sum(r['runtime_seconds'] for r in rows))
    return cached_run(out, f'stability_{stem}_consensus_s{seed:03}', protocol, operation)


def calibration_field(t, x):
    # Known generating coefficients are used only to simulate the independent
    # observation; fitted candidates and the selector never receive them.
    field = np.zeros((len(t), len(x)))
    for mode, amplitude, phase in CALIBRATION_MODES:
        k = mode * 2*np.pi/20.
        initial = amplitude * (np.ones_like(x) if mode == 0 else np.sin(k*x+phase))
        rate = .04 - .18 * abs(k)**1.65
        field += np.exp(rate*t[:, None]) * initial
    return field


def family_run(out, noise, seed):
    data, cfg, truth, mseed = observed_inputs(RIESZ, noise, seed)
    cfg = dataclasses.replace(cfg, p_values=(0,), max_patterns_per_c=None)
    clean_calibration = calibration_field(data.t, data.x)
    cseed = int(np.random.SeedSequence([seed, 20261104, 808]).generate_state(1, dtype=np.uint64)[0])
    observed = add_multiplicative_uniform_noise(clean_calibration, noise, cseed)
    rows = []
    for family in ('riesz', 'spectral_directional'):
        protocol = dict(stage='family_fit', family=family, noise=noise, seed=seed,
                        config=config_to_dict(cfg), observed_sha256=digest(data.U), measurement_seed=mseed,
                        calibration_sha256=digest(observed), calibration_measurement_seed=cseed,
                        initial_field='independently known bandlimited initial field', initial_rate='prescribed zero',
                        calibration_modes=CALIBRATION_MODES)
        def operation():
            bank = make_bank(data, cfg, family=family)
            result, _ = fit(bank, cfg)
            model = result['selected']
            predicted = predict_periodic_linear(model, data.t, data.x, clean_calibration[0],
                                               initial_rate=np.zeros(len(data.x)), space_kind=family)
            metrics = matched_errors(RIESZ, model, truth)
            if family != 'riesz':
                metrics['operator_structure_ok'] = False
            return dict(selected=model, metrics=metrics,
                        calibration_observed_error=field_relative_error(predicted, observed),
                        calibration_clean_diagnostic_error=field_relative_error(predicted, clean_calibration))
        rows.append(cached_run(out, f'family_{family}_n{noise:g}_s{seed:03}', protocol, operation))
    choice = select_family_by_calibration(
        {r['protocol']['family']: r['selected'] for r in rows},
        CalibrationTrajectory(data.t, data.x, observed, clean_calibration[0], np.zeros(len(data.x))))
    for score in choice['ranking']:
        cached = next(r for r in rows if r['protocol']['family'] == score['family'])
        if not np.isclose(score['observed_error'], cached['calibration_observed_error'], rtol=1e-9, atol=1e-10):
            raise ValueError('Cached calibration prediction differs; use a fresh output directory')
    chosen = next(r for r in rows if r['protocol']['family'] == choice['selected_family'])
    metrics = dict(chosen['metrics'])
    if choice['numerical_tie']:
        metrics['operator_structure_ok'] = False
    return dict(stage='family_choice', noise=noise, seed=seed, family=chosen['protocol']['family'],
                numerical_tie=choice['numerical_tie'], score_gap=choice['score_gap'], score_tolerance=1e-8,
                family_correct=chosen['protocol']['family']=='riesz' and not choice['numerical_tie'], selected=chosen['selected'],
                metrics=metrics, candidates=[dict(family=r['protocol']['family'],
                observed_error=r['calibration_observed_error'], clean_error=r['calibration_clean_diagnostic_error']) for r in rows])


def aggregate(rows, stage):
    groups = {}
    for row in rows:
        if stage == 'grid':
            key = row['protocol']['method']
        elif stage == 'stability':
            key = row['protocol']['system']
        else:
            key = str(row['noise'])
        groups.setdefault(key, []).append(row)
    summaries = []
    for group, grp in sorted(groups.items()):
        for arm in (('baseline', 'consensus') if stage=='stability' else ('selected',)):
            selected = [r['baseline'] if arm=='baseline' else r for r in grp]
            m = [r['metrics'] for r in selected]
            matched = [r['metrics'] for r in selected if r['metrics']['support_power_ok']
                       and (stage != 'family' or r['family_correct'])]
            entry = dict(stage=stage, group=group, arm=arm, n=len(m),
                         support=sum(r['support_power_ok'] for r in m),
                         complete=sum(r['operator_structure_ok'] for r in m), errors_n=len(matched))
            for metric in ('e_alpha', 'e_beta_max', 'e_xi_l2', 'full_data_rel_l2'):
                vals = [r[metric] for r in (m if metric=='full_data_rel_l2' else matched) if r.get(metric) is not None]
                entry[metric] = float(np.mean(vals)) if vals else None
            if stage == 'family':
                entry['family_correct'] = sum(r['family_correct'] for r in grp)
                entry['numerical_ties'] = sum(r.get('numerical_tie', False) for r in grp)
            else:
                entry['runtime_seconds_mean'] = float(np.mean([r['runtime_seconds'] +
                    (r.get('fold_runtime_seconds', 0.) if arm=='consensus' else 0.) for r in selected]))
            summaries.append(entry)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('grid','stability','family','all'), default='all')
    parser.add_argument('--seeds', nargs='+', type=int, default=None,
                        help='Override the archived defaults: 5 seeds for grid/stability, 20 for family')
    parser.add_argument('--out', type=Path, default=OUTPUT_ROOT/'additional_selectors')
    args = parser.parse_args()
    if args.seeds is not None and (len(args.seeds) != len(set(args.seeds)) or min(args.seeds) < 0):
        parser.error('Provide distinct nonnegative seeds')
    with output_directory(args.out):
        environment = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                           threads={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
                           protocol_version=1)
        check_environment(args.out/'environment.json', environment, any(p.name != 'environment.json' for p in args.out.glob('*.json')))
        stages = ('grid','stability','family') if args.stage=='all' else (args.stage,)
        for stage in stages:
            seeds = args.seeds if args.seeds is not None else list(range(20 if stage == 'family' else 5))
            if stage=='grid':
                rows = [r for s in seeds for r in grid_run(args.out, s)]
            elif stage=='stability':
                rows = [stability_run(args.out, name, s) for name in (FADE,RIESZ) for s in seeds]
            else:
                rows = [family_run(args.out, noise, s) for noise in (5.,10.) for s in seeds]
                write_json(args.out/'family_choices.json', safe(rows))
            summary = aggregate(rows, stage)
            write_json(args.out/f'{stage}_summary.json', safe(summary))
            write_csv(args.out/f'{stage}_summary.csv', safe(summary))


if __name__ == '__main__':
    main()
