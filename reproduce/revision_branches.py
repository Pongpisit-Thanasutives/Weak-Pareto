"""Controlled Caputo branch comparison and prediction on new initial fields.

From the code root, run with PYTHONPATH=. and a single BLAS thread.
The support (one linear Riesz term) is fixed. Its spatial order and coefficient
are fitted independently in each temporal branch using the publication weak
features, branch-confined interpolants, train/validation row split and ridge.
Three initial fields separate fitting, optional branch calibration and testing.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec

from fpde_datasets import GridDataset, _mittag_leffler_e_alpha_1, add_multiplicative_uniform_noise
from pareto_fde_discovery import DiscoveryConfig, ParetoFDEOptimizer, train_val_split
from reproduce._revision_io import OUTPUT_ROOT, check_values, output_directory, write_csv, write_json
from temporal_modes import infer_alpha_mode
from weak_pareto_fde_discovery import WeakFractionalFeatureBank

ALPHAS = (0.82, 1.0, 1.65)
NOISE = (0.0, 1.0, 5.0)
BETA, COEFFICIENT = 1.7, 0.12
NEAR_TIE = 1.10
MODES = {
    'training': [(1, 1.0, 0.0), (2, 0.55, 0.35), (3, 0.30, -0.25)],
    'calibration': [(1, 0.35, -0.45), (3, 1.0, 0.65), (4, 0.32, 0.20)],
    'test': [(2, 0.32, -0.18), (4, 0.75, -0.55), (5, 0.65, 0.80)],
}
DEFAULT_OUTPUT = OUTPUT_ROOT / 'branches'


def exact_decay(t, alpha, decay):
    """Independent Laplace inversion of s^(alpha-1)/(s^alpha+decay).

    The branch-cut integral is parameterised by rate=decay^(1/alpha)*exp(y).
    For alpha>1 the conjugate pole residues must be added. Only used to
    generate reference fields at the three prescribed true orders.
    """
    if alpha == 1.0:
        return np.exp(-decay * t)
    if decay <= 0:
        raise ValueError('Laplace branch-cut quadrature requires positive decay')
    scale = decay**(1.0 / alpha)
    angle = np.pi * alpha
    def integrand(y):
        kernel = np.sin(angle) / (2 * np.pi * (np.cosh(alpha * y) + np.cos(angle)))
        return kernel * np.exp(-scale * np.exp(y) * t)
    values, _ = quad_vec(integrand, -55., 55., epsabs=1e-13, epsrel=1e-13)
    if alpha > 1:
        pole_angle = np.pi / alpha
        values += 2 / alpha * np.exp(scale * t * np.cos(pole_angle)) * np.cos(scale * t * np.sin(pole_angle))
    if abs(values[0] - 1.0) > 1e-10:
        raise ArithmeticError('Laplace inversion failed initial-value check')
    values[0] = 1.0
    return values


def modal_field(t, x, modes, alpha, beta, coefficient, *, reference=False):
    """Common branch-valid modal solver. Initial rate is prescribed zero for alpha>1."""
    field = np.zeros((len(t), len(x)))
    for k, amplitude, phase in modes:
        decay = coefficient * k**beta
        # The maximum term in the alternating series grows roughly
        # exponentially in T * decay**(1/alpha). Switch to Laplace
        # inversion before cancellation compromises double precision.
        if reference or (decay > 0 and t[-1] * decay**(1 / alpha) > 10):
            multiplier = exact_decay(t, alpha, decay)
        else:
            multiplier = _mittag_leffler_e_alpha_1(alpha, -decay * t**alpha)
        field += amplitude * multiplier[:, None] * np.sin(k * x + phase)
    if not np.all(np.isfinite(field)):
        raise ArithmeticError('Nonfinite modal propagation')
    return field


def field_error(predicted, reference):
    """Relative L2 error over positive times; denominators are common to all candidates."""
    return float(np.linalg.norm(predicted[1:] - reference[1:]) / np.linalg.norm(reference[1:]))


def one_fit(t, x, true_alpha, noise, seed, reference, cfg, floor):
    data = GridDataset(reference['training'], t, x, 'branch_control', '',
                       recommended_backend='spectral_l1')
    cfg = replace(cfg, noise_percent=noise, seed=seed)
    bank = WeakFractionalFeatureBank(data, cfg, test_counts=(24, 32), space_kind='riesz')
    bank.precompute(verbose=False)
    train, validation = train_val_split(bank.n_points, cfg.val_fraction, seed)
    optimizer = ParetoFDEOptimizer(bank, train, validation, cfg)
    calibration_obs = add_multiplicative_uniform_noise(reference['calibration'], noise, 100_000 + seed)
    persistence = np.broadcast_to(reference['test'][0], reference['test'].shape)
    persistence_error = field_error(persistence, reference['test'])
    rows = []
    for i, mode in enumerate(bank.available_alpha_modes()):
        model = optimizer._optimize_fixed_pattern_mode((0,), seed=seed + 1009 * i, alpha_mode=mode)
        alpha = float(model.alpha)
        beta, c = float(model.beta_tuple[0]), float(model.coefficients[0])
        cal = modal_field(t, x, MODES['calibration'], alpha, beta, c)
        test = modal_field(t, x, MODES['test'], alpha, beta, c)
        y = bank.target(alpha, alpha_mode=mode)[validation]
        lo, hi = bank.alpha_bounds(mode)
        rows.append(dict(true_alpha=true_alpha, noise_percent=noise, seed=seed,
                         mode=mode, alpha=alpha, beta=beta, coefficient=c,
                         alpha_error=alpha-true_alpha,
                         at_branch_endpoint=mode != 'integer' and min(abs(alpha-lo), abs(alpha-hi)) <= 1e-5,
                         correct_branch=mode == infer_alpha_mode(true_alpha),
                         validation_mse=model.val_mse, validation_target_variance=float(np.var(y)),
                         val_rel_mse=model.val_rel_mse,
                         calibration_field_error=field_error(cal, calibration_obs),
                         test_field_error=field_error(test, reference['test']),
                         test_change_error=field_error(test, reference['test'])/persistence_error,
                         persistence_field_error=persistence_error, true_solver_floor=floor))
    raw = min(rows, key=lambda row: row['val_rel_mse'])
    near = [row for row in rows if row['val_rel_mse'] <= NEAR_TIE * raw['val_rel_mse']]
    tie = min(near, key=lambda row: row['calibration_field_error'])
    common = min(rows, key=lambda row: row['calibration_field_error'])
    for row in rows:
        row.update(selected_internal=row is raw, enters_near_tie=row in near,
                   selected_tie=row is tie, selected_common=row is common)
    return rows


def aggregate(rows):
    out = []
    for alpha in ALPHAS:
        for noise in NOISE:
            group = [r for r in rows if r['true_alpha'] == alpha and r['noise_percent'] == noise]
            if not group:
                continue
            n = len({r['seed'] for r in group})
            record = dict(true_alpha=alpha, noise_percent=noise, n=n,
                          truth_in_near_tie=sum(r['correct_branch'] and r['enters_near_tie'] for r in group))
            for name in ('internal', 'tie', 'common'):
                sel = [r for r in group if r['selected_'+name]]
                hits = sum(r['correct_branch'] for r in sel)
                record[name+'_correct'] = hits
                z = 1.959963984540054
                p = hits / n
                centre = (p + z*z/(2*n)) / (1 + z*z/n)
                margin = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
                record[name+'_branch_wilson_lo'] = max(0., centre - margin)
                record[name+'_branch_wilson_hi'] = min(1., centre + margin)
                record[name+'_complete'] = sum(r['correct_branch'] and abs(r['alpha_error']) <= .15
                                                 and abs(r['beta']-BETA) <= .15 for r in sel)
                record[name+'_subunit'] = sum(r['mode'] == 'fractional_subunit' for r in sel)
                record[name+'_integer'] = sum(r['mode'] == 'integer' for r in sel)
                record[name+'_superunit'] = sum(r['mode'] == 'fractional_superunit' for r in sel)
                record[name+'_at_bound'] = sum(r['at_branch_endpoint'] for r in sel)
                record[name+'_signed_alpha_mean'] = float(np.mean([r['alpha_error'] for r in sel]))
                record[name+'_test_median'] = float(np.median([r['test_field_error'] for r in sel]))
            record['persistence'] = group[0]['persistence_field_error']
            record['true_solver_floor'] = group[0]['true_solver_floor']
            out.append(record)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(20)))
    parser.add_argument('--alpha', type=float, nargs='+', default=ALPHAS, choices=ALPHAS)
    parser.add_argument('--noise', type=float, nargs='+', default=NOISE, choices=NOISE)
    args = parser.parse_args()
    check_values(parser, args, 'seeds', 'alpha', 'noise')
    with output_directory(args.outdir):
        run(args)


def run(args):
    t = np.linspace(0., 2., 96)
    x = np.arange(64) * 2 * np.pi / 64
    config = DiscoveryConfig(alpha_grid=np.linspace(0.65, 1.85, 47), beta_grid=np.linspace(0.5, 2.3, 59),
                             p_values=(0,), cmax=1, ridge=1e-3, spectral_riesz=True,
                             maxiter=24, popsize=7, polish=False, progress=False, progress_de=False)
    rows = []
    for alpha in args.alpha:
        reference = {key: modal_field(t, x, modes, alpha, BETA, COEFFICIENT, reference=True)
                     for key, modes in MODES.items()}
        floor = field_error(modal_field(t, x, MODES['test'], alpha, BETA, COEFFICIENT), reference['test'])
        if floor > 1e-10:
            raise ArithmeticError(f'Solver disagreement {floor:.2e}')
        for noise in args.noise:
            for seed in args.seeds:
                rows.extend(one_fit(t, x, alpha, noise, seed, reference, config, floor))
            print(f'completed true alpha={alpha} noise={noise}%, {len(args.seeds)} seeds', flush=True)
    manifest = {'fixed_support': 'one linear periodic Riesz term', 'alpha': args.alpha,
                'beta': BETA, 'diffusion': COEFFICIENT, 'noise_percent': args.noise, 'seeds': args.seeds,
                'modes_amplitude_phase': MODES, 'prescribed_superunit_initial_rate': 0,
                'internal_split': 'disjoint weak rows from the same field, 25 percent validation',
                'selection_coefficients': 'training-only ridge, no post-selection polish',
                'near_tie_factor': NEAR_TIE, 'grid': [96,64], 'horizon': 2,
                'fit_noise_seed': 'seed', 'calibration_noise_seed': '100000+seed',
                'known_input': 'initial fields prescribed independently of measured perturbed trajectories',
                'truth_generation': 'Laplace branch-cut quadrature and residues; exponential at alpha=1',
                'prediction': 'Mittag-Leffler series, with Laplace inversion for large alternating terms', 'test_error': 'positive times only'}
    write_csv(args.outdir/'candidates.csv', rows)
    write_csv(args.outdir/'summary.csv', aggregate(rows))
    write_json(args.outdir/'manifest.json', manifest)


if __name__=='__main__':
    main()
