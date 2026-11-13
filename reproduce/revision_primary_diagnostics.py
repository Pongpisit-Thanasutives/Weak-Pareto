"""Build every primary Riesz table and diagnostic from the independent-noise cohort.

The --margins stage repeats the full selector with a shared fixed-pattern fit
cache across the three margins. Other stages replay archived parameters.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import dataclasses
import functools
import json
from pathlib import Path

import numpy as np

from identity_ambiguity import compare_identity_alternative
from pareto_fde_discovery import train_val_split
from reproduce._repro_common import NICE_NAME, coefficient_truth, matched_errors
from reproduce._revision_io import OUTPUT_ROOT, REFERENCE_ROOT, output_directory, write_csv, write_json
from reproduce.make_equations import equation_latex, true_equation_latex
from reproduce.make_forward import _simulate, _field_error
from reproduce.revision_independent_noise import measurement_seed
from reproduce.revision_riesz import SYSTEMS, family_profile, field_hash, record_bank, settings, json_value
from weak_pareto_fde_discovery import build_best_subset_pareto_problem, run_best_subset_pareto_de
# revision_selector supports direct-script imports and is retained unchanged.
from reproduce.run_local_order_identifiability import _orthogonal_projector_action, fixed_support_profile


def selected_sensitivity(bank, model):
    p, b = list(model['p_tuple']), list(model['beta_tuple'])
    eligible = [j for j in range(len(b)) if p[j] == 0 and b[j] > 0]
    if not eligible:
        return dict(term_index=None, selected_beta=None, sensitivity=None, derivative_scheme='term absent')
    j = max(eligible, key=b.__getitem__)
    a, mode = model['alpha'], model['alpha_mode']
    X = bank.library_exact(a, p, b, mode)
    lo, hi = b.copy(), b.copy()
    lo[j] = max(min(v for v in bank.beta_grid if v > 0), b[j]-1e-4)
    hi[j] = min(max(bank.beta_grid), b[j]+1e-4)
    dx = (bank.library_exact(a,p,hi,mode)[:,j]-bank.library_exact(a,p,lo,mode)[:,j])/(hi[j]-lo[j])
    return dict(term_index=j, selected_beta=b[j],
                sensitivity=float(np.linalg.norm(dx-_orthogonal_projector_action(X,dx))/np.linalg.norm(X[:,j])),
                derivative_scheme='central' if np.isclose(hi[j]-lo[j],2e-4) else 'boundary')


def load_records(fits):
    return [json.loads(path.read_text()) for path in sorted(fits.glob('*.json'))]


def tables(out, records):
    main = []
    for system in SYSTEMS:
        group = [r for r in records if r['system']==system and r['factor']==1 and r['noise']==10 and r['seed']<5]
        if len(group)!=5:
            raise ValueError(f'Incomplete primary first-five cohort for {system}')
        matched = [r for r in group if r['metrics']['support_power_ok']]
        row = dict(benchmark=NICE_NAME[SYSTEMS[system]], noise_percent=10, n_seeds=5,
                   support_power_recovery=len(matched), operator_structure_recovery=sum(r['metrics']['operator_structure_ok'] for r in group))
        for key in ('e_alpha','e_beta_max','e_xi_max','e_xi_l2','full_data_rel_l2'):
            values = [r['selected'][key] for r in group] if key=='full_data_rel_l2' else [r['metrics'][key] for r in matched]
            row[key] = float(np.mean(values)) if values else None
            row[key+'_sd'] = float(np.std(values,ddof=1)) if len(values)>1 else None
        main.append(row)
    write_csv(out/'table_main_riesz.csv', main)
    equations, forward = [], []
    for system,name in SYSTEMS.items():
        reference, cfg, truth, _, _ = settings(system,1,0,0)
        true_terms = [(p,b,c) for (p,b),c in zip(truth.expected_terms,coefficient_truth(name))]
        floor = _field_error(_simulate(reference.U[0],reference.t,reference.x,truth.expected_alpha,true_terms,'riesz'),reference.U)
        for noise in (0,5):
            group = [r for r in records if r['system']==system and r['factor']==1 and r['noise']==noise and r['seed']<5]
            if len(group)!=5:
                raise ValueError(f'Incomplete representative-model cohort for {system}/{noise}')
            err = lambda r: float('inf') if r['metrics']['e_beta_max'] is None else r['metrics']['e_beta_max']
            median = sorted(map(err,group))[len(group)//2]
            tied = [r for r in group if err(r)==median]
            record = min(tied,key=lambda r:(float('inf') if r['metrics']['e_xi_max'] is None else r['metrics']['e_xi_max'],r['seed']))
            model = record['selected']; metrics=record['metrics']
            terms = list(zip(model['p_tuple'],model['beta_tuple'],model['coefficients']))
            equations.append(dict(benchmark=NICE_NAME[name],noise=noise,seed=record['seed'],
                                  recovered=metrics['operator_structure_ok'],true_eq=true_equation_latex(name,truth),
                                  discovered_eq=equation_latex(name,model['alpha'],terms,model['alpha_mode'])))
            predicted = _simulate(reference.U[0],reference.t,reference.x,model['alpha'],terms,'riesz')
            forward.append(dict(benchmark=NICE_NAME[name],noise=noise,e_floor=floor,e_field=_field_error(predicted,reference.U),
                                support_power_recovered=metrics['support_power_ok'],operator_recovered=metrics['operator_structure_ok'],
                                seed=record['seed'],reference_seed=0,reference_clean_sha256=field_hash(reference.U)))
    write_csv(out/'table_equations_riesz.csv',equations)
    write_csv(out/'table_forward_riesz.csv',forward)
    # Match the full manuscript tolerance table without reselecting any model.
    tolerance=[]
    for system,name in SYSTEMS.items():
        group=[r for r in records if r['system']==system and r['factor']==1 and r['noise']==10 and r['seed']<5]
        _,_,truth,_,_=settings(system,1,10,0)
        for tau in (.05,.10,.15,.20):
            good=0
            for r in group:
                m = r['metrics']; model = r['selected']
                orders = sorted(model['beta_tuple'])
                good += bool(m['support_power_ok'] and m['alpha_mode_ok'] and m['e_alpha'] <= tau
                             and abs(orders[0]) <= 1e-8 and abs(orders[1]-truth.expected_terms[1][1]) <= tau)
            tolerance.append(dict(system=system,noise=10,n=5,tolerance=tau,n_complete=good))
    write_csv(out/'operator_tolerance.csv',tolerance)
    two_point=[]
    for r in records:
        if r['factor']!=1 or r['noise']!=10 or r['seed']>=5:
            continue
        first,second=(r['best_by_c'][str(c)]['val_rel_mse'] for c in (1,2))
        delta=float(np.log10(first)-np.log10(second))
        two_point.append(dict(system=r['system'],seed=r['seed'],val_c1=first,val_c2=second,
                              delta12=delta,clears_010=delta>.10,clears_015=delta>.15,clears_020=delta>.20))
    write_csv(out/'two_point_margins.csv',two_point)


def diagnostics(out, records):
    if len(records) != 220:
        raise ValueError('The primary diagnostic stage requires the complete 220-model cohort')
    provenance, identities, sensitivities = [], [], []
    for record in records:
        bank, info = record_bank(record,allow_platform_roundoff=True)
        keys={k:record[k] for k in ('system','factor','noise','seed')}
        provenance.append(dict(**keys,**info))
        if record['noise'] in (5,10):
            tr,va=train_val_split(bank.n_points,bank.config.val_fraction,record['seed'])
            comparison=compare_identity_alternative(bank,record['selected'],tr,va,bank.config.ridge)
            if comparison is not None:
                identities.append(dict(**keys,measurement_seed=record.get('measurement_seed'),**comparison))
        if record['factor']==1 and record['noise']==10 and record['seed']<5:
            sensitivities.append(dict(**keys,**selected_sensitivity(bank,record['selected'])))
    write_json(out/'field_replay_validation.json',provenance)
    write_json(out/'identity_alternatives.json',json_value(identities))
    simple_keys=('system','factor','noise','seed','measurement_seed','positive_order','abs_correlation','selected_exact_score',
                 'identity_substitution_score','relative_score_change','ambiguous')
    write_csv(out/'identity_substitutions.csv',[{k:r[k] for k in simple_keys} for r in identities])
    write_csv(out/'fitted_sensitivity.csv',sensitivities)
    rows=[]
    for seed in range(20):
        for noise in (0,5,10):
            if noise or seed<5:
                rows.extend(family_profile(noise,seed,measurement_seed=measurement_seed(seed) if noise else None))
    write_csv(out/'family_profiles.csv',rows)
    local_results, local_profiles=[],[]
    for system,name in SYSTEMS.items():
        for noise in (2,5,10):
            for seed in range(5):
                result,profile=fixed_support_profile(NICE_NAME[name],name,noise,seed,
                                                    measurement_seed=measurement_seed(seed))
                result['measurement_seed']=measurement_seed(seed)
                local_results.append(result)
                local_profiles.extend(profile)
    write_csv(out/'local_order_results.csv',local_results)
    write_csv(out/'local_order_profiles.csv',local_profiles)
    local_summary=[]
    for system,name in SYSTEMS.items():
        for noise in (2,5,10):
            group=[r for r in local_results if r['dataset']==name and r['noise_percent']==noise]
            values=[r['abs_beta_error'] for r in group]
            local_summary.append(dict(system=system,noise=noise,n=len(group),
                                      mean_abs_beta_error=float(np.mean(values)),
                                      sample_sd_abs_beta_error=float(np.std(values,ddof=1))))
    write_csv(out/'local_order_summary.csv',local_summary)


def margin_case(task):
    system,seed,fits=task
    data,cfg,truth,counts,widths=settings(system,1,10,seed)
    from reproduce.revision_riesz import build_bank
    bank=build_bank(data,cfg,counts,widths,measurement_seed=measurement_seed(seed))
    bank.precompute(verbose=False)
    problem=build_best_subset_pareto_problem(bank,cfg)
    original=problem.optimizer.optimize_fixed_pattern
    @functools.lru_cache(maxsize=None)
    def fixed_fit(p, seed):
        return original(p,seed=seed)
    def fit_copy(p, *, seed):
        return copy.deepcopy(fixed_fit(tuple(p),seed))
    problem.optimizer.optimize_fixed_pattern=fit_copy
    result=[]
    for margin in (.10,.15,.20):
        cm=dataclasses.replace(cfg,two_point_elbow_margin=margin)
        summary=run_best_subset_pareto_de(problem,cm,data=data,verbose=False,export_selected_fde=False)
        selected=summary['selected']; metric=matched_errors(SYSTEMS[system],selected,truth)
        if margin == .15:
            source=json.loads((fits/f'{system}_x1_n10_s{seed:03d}.json').read_text())['selected']
            if selected['p_tuple'] != source['p_tuple'] or selected['alpha_mode'] != source['alpha_mode']:
                raise ValueError(f'Default-margin replay changed the selected structure for {system}/{seed}')
            for key in ('alpha','beta_tuple','coefficients','full_data_rel_l2'):
                np.testing.assert_allclose(selected[key],source[key],rtol=1e-7,atol=1e-10,
                                           err_msg=f'Default-margin replay mismatch: {system}/{seed}/{key}')
        result.append(dict(system=system,seed=seed,noise=10,margin=margin,measurement_seed=measurement_seed(seed),
                           clean_sha256=field_hash(data.U),noisy_sha256=field_hash(bank.U),
                           support_recovery=metric['support_power_ok'],complete_recovery=metric['operator_structure_ok'],
                           stop_reason=summary['auto_stop']['reason'],selected=selected,
                           sensitivity=selected_sensitivity(bank,selected) if margin==.15 else None))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fits',type=Path,default=REFERENCE_ROOT/'primary_riesz'/'runs')
    parser.add_argument('--out',type=Path,default=OUTPUT_ROOT/'primary_riesz_diagnostics')
    parser.add_argument('--stage',choices=('all','tables','diagnostics','margins'),default='all')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('workers must be positive')
    with output_directory(args.out):
        records=load_records(args.fits)
        if args.stage in ('all','tables'):
            tables(args.out,records)
        if args.stage in ('all','diagnostics'):
            diagnostics(args.out,records)
        if args.stage in ('all','margins'):
            with ProcessPoolExecutor(args.workers) as pool:
                rows=[r for group in pool.map(margin_case,[(s,i,args.fits) for s in SYSTEMS for i in range(5)]) for r in group]
            write_json(args.out/'full_selector_margins.json',json_value(rows))
            summary=[]
            for s in SYSTEMS:
                for m in (.10,.15,.20):
                    group=[r for r in rows if r['system']==s and r['margin']==m]
                    summary.append(dict(system=s,margin=m,n=len(group),n_support=sum(r['support_recovery'] for r in group),
                                        n_complete=sum(r['complete_recovery'] for r in group)))
            write_csv(args.out/'full_selector_margin_summary.csv',summary)


if __name__=='__main__':
    main()
