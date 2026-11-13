"""Predict a new periodic field from all 20 primary short-window space-Riesz 5% fits.

The reference is the exact integer-time exponential propagator. Linear fitted
models use the branch-appropriate modal solution, with zero prescribed initial
velocity if superunit. Nonlinear fits, if present, use the same Fourier grid
with product integration in time, verified by temporal refinement. No seed,
term or parameter is chosen using the held-out trajectory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import gamma

from fpde_datasets import _mittag_leffler_e_alpha_1
from reproduce._revision_io import OUTPUT_ROOT, REFERENCE_ROOT, output_directory, write_csv, write_json
from reproduce.revision_branches import exact_decay, field_error
from temporal_modes import infer_alpha_mode
from reproduce.revision_independent_noise import measurement_seed
from reproduce.revision_riesz import record_bank

TEST_MODES = [(0, 0.6, 0.0), (2, 0.32, -0.18), (4, 0.75, -0.55),
              (7, 0.65, 0.80), (11, 0.24, 0.30)]
DOMAIN, HORIZON = 20.0, 1.0
TRUE = dict(alpha=1., alpha_mode='integer', p_tuple=[0,0],
            beta_tuple=[0.,1.65], coefficients=[0.04,0.18])


def symbol(k, beta):
    return np.ones_like(k) if beta == 0 else -(np.abs(k)**beta)


def solve_linear(t, x, model, *, reference=False):
    result = np.zeros((len(t), len(x)))
    for mode, amplitude, phase in TEST_MODES:
        k = mode * 2 * np.pi / DOMAIN
        initial = amplitude * np.ones_like(x) if mode == 0 else amplitude * np.sin(k*x+phase)
        rate = sum(c * symbol(k, b) for c,b in zip(model['coefficients'], model['beta_tuple']))
        alpha = model['alpha']
        if reference:
            amplitude_path = np.exp(rate*t)
        elif rate < 0 and t[-1]*(-rate)**(1/alpha) > 10:
            amplitude_path = exact_decay(t, alpha, -rate)
        else:
            amplitude_path = _mittag_leffler_e_alpha_1(alpha, rate*t**alpha)
        result += amplitude_path[:,None] * initial
    return result


def nonlinear_pece(t, x, model):
    """Product-integration predictor-corrector for u=u0+I^alpha F(u) (zero superunit rate)."""
    alpha = model['alpha']
    p, b, c = model['p_tuple'], model['beta_tuple'], model['coefficients']
    k = 2 * np.pi * np.fft.fftfreq(len(x), d=x[1]-x[0])
    symbols = [symbol(k, beta) for beta in b]
    def rhs(u):
        uhat = np.fft.fft(u)
        return sum(coeff * u**power * np.fft.ifft(sym * uhat).real
                   for power, coeff, sym in zip(p,c,symbols))
    initial = solve_linear(np.array([0.]), x, TRUE)[0]
    out = np.empty((len(t), len(x)))
    out[0] = initial
    force = np.empty_like(out)
    force[0] = rhs(initial)
    h = t[1]-t[0]
    lag = np.arange(len(t), dtype=float)
    predictor = np.diff(lag**alpha) * h**alpha/gamma(alpha+1)
    corrector = np.diff(lag**(alpha+1), n=2)
    norm = h**alpha/gamma(alpha+2)
    for n in range(len(t)-1):
        pred = initial + predictor[:n+1][::-1] @ force[:n+1]
        a0 = n**(alpha+1) - (n-alpha)*(n+1)**alpha
        history = a0*force[0] + corrector[:n][::-1] @ force[1:n+1]
        out[n+1] = initial + norm*(history + rhs(pred))
        if not np.all(np.isfinite(out[n+1])) or np.max(np.abs(out[n+1])) > 1e8:
            raise ArithmeticError('nonlinear integrator did not produce a bounded field')
        force[n+1] = rhs(out[n+1])
    return out


def predict(t, x, model):
    if all(p == 0 for p in model['p_tuple']):
        return solve_linear(t, x, model), 0.
    # Repeat at two/four times the output resolution. Avoid accepting an
    # under-resolved forecast as evidence of model error.
    coarse = nonlinear_pece(np.linspace(0.,HORIZON,2*(len(t)-1)+1),x,model)[::2]
    fine = nonlinear_pece(np.linspace(0.,HORIZON,4*(len(t)-1)+1),x,model)[::4]
    delta = field_error(coarse,fine)
    if not np.isfinite(delta) or delta > 1e-3:
        raise ArithmeticError(f'nonlinear refinement difference {delta:.4g} exceeds 1e-3')
    return fine, delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits', type=Path, default=REFERENCE_ROOT/'primary_riesz'/'runs')
    parser.add_argument('--outdir', type=Path, default=OUTPUT_ROOT/'primary_riesz_predictions')
    parser.add_argument('--legacy-shared-noise', action='store_true',
                        help='Explicitly replay the historical shared measurement-noise protocol')
    parser.add_argument('--allow-platform-roundoff', action='store_true',
                        help='Validate archived exact residuals when regenerated field hashes differ')
    args = parser.parse_args()
    with output_directory(args.outdir):
        run(args)


def run(args):
    t = np.linspace(0.,HORIZON,90)
    x = DOMAIN*np.arange(96)/96
    ref = solve_linear(t,x,TRUE,reference=True)
    persistence = field_error(np.broadcast_to(ref[0],ref.shape),ref)
    floor = field_error(solve_linear(t,x,TRUE),ref)
    if floor > 1e-10:
        raise ArithmeticError(f'Unacceptable true-model solver discrepancy {floor:.3g}')
    rows = []
    for seed in range(20):
        path = args.fits / f'space_x1_n5_s{seed:03d}.json'
        contents = path.read_bytes()
        data = json.loads(contents)
        if (data['system'], data['factor'], data['noise'], data['seed'], data['engine'],
                data.get('spatial_family')) != ('space', 1, 5, seed, 'explicit', 'riesz'):
            raise ValueError(f'Expected authoritative explicit 5% short space-Riesz result in {path}')
        expected_measurement = seed if getattr(args, 'legacy_shared_noise', False) else measurement_seed(seed)
        if data.get('measurement_seed', seed) != expected_measurement:
            raise ValueError(f'Incorrect measurement seed/protocol in {path}')
        _, provenance = record_bank(data, allow_platform_roundoff=getattr(args, 'allow_platform_roundoff', False))
        model = data['selected']
        if (not model['p_tuple'] or len(model['p_tuple']) != len(model['beta_tuple'])
                or len(model['p_tuple']) != len(model['coefficients'])
                or any(int(p) != p or p < 0 for p in model['p_tuple'])
                or not all(np.isfinite(b) and b >= 0 for b in model['beta_tuple'])
                or not np.all(np.isfinite(model['coefficients']))
                or not 0 < model['alpha'] < 2
                or model['alpha_mode'] != infer_alpha_mode(model['alpha'])):
            raise ValueError(f'Invalid fitted parameters in {path}')
        parameters = {key: model[key] for key in ('alpha_mode','alpha','p_tuple','beta_tuple','coefficients')}
        param_hash = hashlib.sha256(json.dumps(parameters, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        row = dict(seed=seed, measurement_seed=expected_measurement,
                   field_bytes_match=provenance['bitwise_field_match'],
                   regenerated_clean_sha256=provenance['regenerated_hashes']['clean_sha256'],
                   regenerated_noisy_sha256=provenance['regenerated_hashes']['noisy_sha256'],
                   source=path.name, engine=data['engine'],
                   fit_file_sha256=hashlib.sha256(contents).hexdigest(), parameter_sha256=param_hash,
                   fit_clean_sha256=data['clean_sha256'], fit_noisy_sha256=data['noisy_sha256'], alpha=model['alpha'], mode=model['alpha_mode'],
                   powers=json.dumps(model['p_tuple']), orders=json.dumps(model['beta_tuple']),
                   coefficients=json.dumps(model['coefficients']), persistence=persistence,
                   true_solver_floor=floor, status='ok', relative_field_error=None,
                   relative_change_error=None, nonlinear_refinement_difference=None,
                   true_final_mean=float(ref[-1].mean()), predicted_final_mean=None)
        try:
            field, delta = predict(t,x,model)
            error = field_error(field,ref)
            if not np.isfinite(error):
                raise ArithmeticError('nonfinite prediction')
            row.update(relative_field_error=error, relative_change_error=error/persistence,
                       nonlinear_refinement_difference=delta, predicted_final_mean=float(field[-1].mean()))
        except (ArithmeticError, RuntimeError, ValueError, OverflowError) as exc:
            row['status'] = str(exc)
        rows.append(row)
    write_csv(args.outdir/'full_riesz_predictions.csv',rows)
    ok = [r for r in rows if r['status']=='ok']
    scores = [r['relative_field_error'] for r in ok]
    summary = dict(n_attempted=len(rows), n_finite=len(ok), n_better_than_persistence=sum(e<persistence for e in scores),
                   median_finite=float(np.median(scores)) if ok else None,
                   quartiles_finite=np.quantile(scores,[.25,.75]).tolist() if ok else None,
                   range_finite=[min(scores),max(scores)] if ok else None,
                   median_error_relative_to_change=float(np.median(scores))/persistence if ok else None,
                   persistence=persistence, true_solver_floor=floor, test_modes=TEST_MODES,
                   domain=DOMAIN,horizon=HORIZON, positive_times_only=True,
                   training_dataset=('legacy shared-noise' if getattr(args, 'legacy_shared_noise', False)
                                     else 'primary independent-noise')+' 5% short-window space-Riesz',
                   test_initial_mean=TEST_MODES[0][1], tested_seeds=list(range(20)),
                   engine='explicit', published_input_directory=(
                       'revision_riesz/runs' if getattr(args, 'legacy_shared_noise', False) else 'primary_riesz/runs'),
                   ordered_parameters_sha256=hashlib.sha256(
                       ''.join(r['parameter_sha256'] for r in rows).encode()).hexdigest())
    write_json(args.outdir/'full_riesz_prediction_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
