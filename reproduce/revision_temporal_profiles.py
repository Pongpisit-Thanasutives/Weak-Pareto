"""Independent-noise, covariance-aware true-support temporal score profiles.

This oracle diagnostic uses exact weak features (no order interpolation), fixes
identity plus one Riesz term, and profiles its positive order. It does not enter
selection. Run from the supplement root with PYTHONPATH=. and one BLAS thread.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.optimize import minimize_scalar

from fractional_weak_form import caputo_l1_adjoint_tests, periodic_riesz_on_tests
from fpde_datasets import add_multiplicative_uniform_noise
from pareto_fde_discovery import ParetoFDEOptimizer, train_val_split, config_to_dict, EPS
from reproduce.profile_temporal_order import _with_field
from reproduce.revision_independent_noise import measurement_seed, MEASUREMENT_NAMESPACE
from reproduce.revision_riesz import settings, build_bank, field_hash
from reproduce._revision_io import output_directory, write_csv, write_json
from temporal_modes import infer_alpha_mode
from weak_pareto_fde_discovery import WeakFractionalFeatureBank


class ExactComposite:
    def __init__(self, target, library):
        self.target_bank, self.library_bank = target, library
        self.alpha_grid, self.beta_grid, self.n_points = target.alpha_grid, library.beta_grid, target.n_points
    def target(self, alpha, alpha_mode=None):
        self.active_alpha = alpha
        return self.target_bank.target_exact(alpha, alpha_mode=alpha_mode)
    def library(self, p_tuple, beta_tuple):
        return self.library_bank.library_exact(self.active_alpha, p_tuple, beta_tuple)


def noise_moments(bank, alpha, beta, coefficients, val_idx, noise):
    """Exact fixed-coefficient noise moments for independent multiplicative noise.

    The residual floor includes target-library covariance. When coefficients
    were fitted to these same noisy observations these expressions are merely
    plug-in diagnostics, not expectations conditional on the fitted estimates.
    """
    time_adj = caputo_l1_adjoint_tests(bank.time_tests, bank.data.t, alpha)
    space_adj = periodic_riesz_on_tests(bank.space_tests, bank.data.x, beta)
    rhs_space = coefficients[0] * bank.space_tests + coefficients[1] * space_adj
    sigma_diag = (noise * .01) ** 2 / 3 * bank.U ** 2
    scale2 = (bank.data.dt * bank.data.dx) ** 2
    target_diag = (time_adj ** 2 @ sigma_diag @ (bank.space_tests ** 2).T).ravel() * scale2
    library_diag = (bank.time_tests ** 2 @ sigma_diag @ (rhs_space ** 2).T).ravel() * scale2
    cross_diag = ((time_adj * bank.time_tests) @ sigma_diag @ (bank.space_tests * rhs_space).T).ravel() * scale2
    pairs = np.zeros((len(bank.time_tests), len(bank.space_tests)))
    pairs.ravel()[val_idx] = 1 / len(val_idx)
    mean_target_map = time_adj.T @ pairs @ bank.space_tests * bank.data.dt * bank.data.dx
    centered_target_floor = target_diag[val_idx].mean() - np.sum(mean_target_map ** 2 * sigma_diag)
    return dict(target_noise_mse=float(target_diag[val_idx].mean()),
                centered_target_noise_variance=float(centered_target_floor),
                fixed_coefficient_library_noise_mse=float(library_diag[val_idx].mean()),
                twice_target_library_noise_covariance=float(2 * cross_diag[val_idx].mean()),
                fixed_coefficient_residual_noise_mse=float((target_diag + library_diag - 2 * cross_diag)[val_idx].mean()))


def profile(system, noise, seed, n_alpha):
    data, config, truth, counts, widths = settings(system, 1, noise, seed)
    config = replace(config, noise_percent=0.0, progress=False, progress_de=False)
    clean = build_bank(data, config, counts, widths)
    clean.precompute(verbose=False)
    observed = add_multiplicative_uniform_noise(data.U, noise, measurement_seed(seed))
    noisy = WeakFractionalFeatureBank(_with_field(data, observed, 'independent_noise'), config,
                 time_tests=clean.time_tests, space_tests=clean.space_tests,
                 time_kind=clean.time_kind, space_kind=clean.space_kind, time_form=clean.time_form)
    noisy.precompute(verbose=False)
    arms = dict(clean=ExactComposite(clean, clean), fully_noisy=ExactComposite(noisy, noisy),
                target_only_noise=ExactComposite(noisy, clean), library_only_noise=ExactComposite(clean, noisy))
    tr, va = train_val_split(clean.n_points, config.val_fraction, seed)
    optimizers = {name: ParetoFDEOptimizer(bank, tr, va, config) for name, bank in arms.items()}
    alpha_values = []
    for mode in clean.available_alpha_modes():
        lo, hi = clean.alpha_bounds(mode)
        alpha_values.extend(np.linspace(lo, hi, n_alpha if mode != 'integer' else 1))
    alpha_values = sorted(set([*alpha_values, float(truth.expected_alpha)]))
    beta_bounds = (min(b for b in config.beta_grid if b > 0), max(config.beta_grid))
    rows = []
    for alpha in alpha_values:
        for arm, optimizer in optimizers.items():
            fit = minimize_scalar(lambda beta: optimizer.evaluate(alpha, (0,0), (0.,beta)).val_rel_mse,
                                  bounds=beta_bounds, method='bounded', options={'xatol':1e-5,'maxiter':120})
            model = optimizer.evaluate(alpha, (0,0), (0.,fit.x))
            # canonicalization leaves beta=0 first because beta>0 in second term.
            target = arms[arm].target(alpha)
            clean_target = clean.target_exact(alpha)
            clean_library = clean.library_exact(alpha, (0,0), (0.,fit.x))
            clean_residual_mse = np.mean((clean_target[va] - clean_library[va] @ model.coefficients) ** 2)
            row = dict(system=system, noise_percent=noise, seed=seed, measurement_seed=measurement_seed(seed),
                       arm=arm, alpha=alpha, alpha_mode=infer_alpha_mode(alpha), best_beta=fit.x,
                       coefficient_identity=model.coefficients[0], coefficient_riesz=model.coefficients[1],
                       validation_numerator=model.val_mse, validation_centered_denominator=float(np.var(target[va])),
                       denominator_regularizer=float(EPS),
                       validation_error=model.val_rel_mse, true_alpha=float(truth.expected_alpha),
                       clean_field_mse_at_fitted_coefficients=float(clean_residual_mse),
                       clean_target_variance=float(np.var(clean_target[va])))
            row.update(noise_moments(clean, alpha, fit.x, model.coefficients, va, noise))
            rows.append(row)
    meta = dict(system=system, noise_percent=noise, seed=seed, measurement_seed=measurement_seed(seed),
                clean_sha256=field_hash(data.U), observed_sha256=field_hash(observed),
                train_rows_sha256=field_hash(tr), validation_rows_sha256=field_hash(va),
                grid=list(data.U.shape), test_counts=list(counts), test_widths=list(widths),
                config=config_to_dict(config), evaluator='exact target and exact library', support='oracle p=(0,0), beta=(0,free)',
                alpha_values=alpha_values, beta_bounds=list(beta_bounds))
    return rows, meta


def figures(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for seed in sorted({r['seed'] for r in rows}):
      for noise in sorted({r['noise_percent'] for r in rows}):
        fig, axes = plt.subplots(2, 3, figsize=(11,6), constrained_layout=True)
        for row_index, system in enumerate(('space','time_space')):
          subset = [r for r in rows if r['system']==system and r['seed']==seed and r['noise_percent']==noise]
          for arm, label in [('clean','Clean'),('fully_noisy','Noisy target + library'),('target_only_noise','Target noise only'),('library_only_noise','Library noise only')]:
            points = [r for r in subset if r['arm']==arm]
            for j, key in enumerate(('validation_numerator','validation_centered_denominator','validation_error')):
              # Each branch is a separate curve: no drawn interpolation across alpha=1.
              for mode in sorted({r['alpha_mode'] for r in points}):
                p = [r for r in points if r['alpha_mode']==mode]
                axes[row_index,j].semilogy([r['alpha'] for r in p],[max(r[key],1e-16) for r in p],
                                          '.-' if mode=='integer' else '-', label=label if mode=='fractional_subunit' else None,
                                          color={'clean':'k','fully_noisy':'C0','target_only_noise':'C1','library_only_noise':'C2'}[arm])
          clean_points=[r for r in subset if r['arm']=='clean']
          for j,key in [(0,'target_noise_mse'),(1,'centered_target_noise_variance')]:
            for mode in sorted({r['alpha_mode'] for r in clean_points}):
              p=[r for r in clean_points if r['alpha_mode']==mode]
              axes[row_index,j].semilogy([r['alpha'] for r in p],[r[key] for r in p],'--',color='C3',label='Target-noise contribution' if mode=='fractional_subunit' else None)
          for j in range(3):
            axes[row_index,j].axvline(subset[0]['true_alpha'],color='0.5',ls=':',lw=1)
            axes[row_index,j].set_xlabel(r'$\alpha$');axes[row_index,j].grid(alpha=.2)
          axes[row_index,0].set_ylabel('Space Riesz' if system=='space' else 'Time–space Riesz')
        for ax,title in zip(axes[0],('Held-out mean squared residual','Centered target variance','Normalized validation score')):
            ax.set_title(title,fontsize=10)
        axes[0,0].legend(fontsize=7)
        fig.suptitle(f'Independent measurement noise: {noise:g}%, seed {seed}; exact true-support profiles')
        stem=out/f'profiles_n{noise:g}_s{seed}'
        fig.savefig(stem.with_suffix('.pdf'));fig.savefig(stem.with_suffix('.png'),dpi=180);plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('results/temporal_profiles'))
    cli.add_argument('--noise',nargs='+',type=float,default=[2.,5.])
    cli.add_argument('--seeds',nargs='+',type=int,default=[0,1])
    cli.add_argument('--n-alpha',type=int,default=41)
    args=cli.parse_args()
    if args.n_alpha<3 or any(n<=0 for n in args.noise):cli.error('positive noise and n-alpha >=3 required')
    started=time.monotonic()
    with output_directory(args.out):
        rows=[];metadata=[]
        for system in ('space','time_space'):
          for noise in args.noise:
            for seed in args.seeds:
              current,meta=profile(system,noise,seed,args.n_alpha)
              rows.extend(current);metadata.append(meta)
              print(system,noise,seed,[(a,min((r for r in current if r['arm']==a),key=lambda r:r['validation_error'])['alpha']) for a in ('clean','fully_noisy','target_only_noise','library_only_noise')],flush=True)
        write_csv(args.out/'profiles.csv',rows)
        minima=[]
        for meta in metadata:
            item={key:meta[key] for key in ('system','noise_percent','seed')}
            for arm in ('clean','fully_noisy','target_only_noise','library_only_noise'):
                subset=[r for r in rows if all(r[k]==v for k,v in item.items()) and r['arm']==arm]
                best=min(subset,key=lambda r:r['validation_error'])
                minima.append(dict(**item,arm=arm,alpha=best['alpha'],score=best['validation_error']))
        write_csv(args.out/'minima.csv',minima)
        write_json(args.out/'metadata.json',dict(schema_version=1,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                   measurement_namespace=MEASUREMENT_NAMESPACE,elapsed_seconds=time.monotonic()-started,runs=metadata))
        figures(rows,args.out)

if __name__=='__main__': main()
