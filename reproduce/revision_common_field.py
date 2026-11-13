"""Complete branchwise search, calibration on a second field, test on a third.

The unrestricted power library is retained unless --linear-only is specified.
If any branch finalist is nonlinear, common-field ranking is unavailable with
this declared linear solver; candidates are never silently removed. Independent
measurement streams and separately prescribed exact initial data are used.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import platform
import statistics
import time
import numpy as np
import scipy
from branch_validation import (CalibrationTrajectory, discover_temporal_branch_candidates,
    predict_periodic_linear, select_branch_by_calibration, field_relative_error,
    UnsupportedPredictionError, PredictionAccuracyError)
from fpde_datasets import GridDataset, add_multiplicative_uniform_noise
from pareto_fde_discovery import DiscoveryConfig
from reproduce.revision_branches import MODES, modal_field, BETA, COEFFICIENT
from reproduce._repro_common import matched_errors
from reproduce.revision_independent_noise import measurement_seed
from reproduce.revision_riesz import settings,build_bank,field_hash,json_value
from reproduce._revision_io import output_directory,write_csv,write_json,check_values,check_environment
from temporal_modes import infer_alpha_mode
from weak_pareto_fde_discovery import WeakFractionalFeatureBank

CALIBRATION_MODES=[(0,.4,0.),(1,.4,-.3),(3,.8,.4),(6,.7,-.65),(9,.3,.3)]
TEST_MODES=[(0,.6,0.),(2,.32,-.18),(4,.75,-.55),(7,.65,.80),(11,.24,.30)]

def stream(seed,which):
    return int(np.random.SeedSequence([seed,20261104,which]).generate_state(1,dtype=np.uint64)[0])

def reference_space(t,x,modes):
    # These parameters generate reference fields only; they never enter ranking.
    out=np.zeros((len(t),len(x)))
    for n,a,phase in modes:
        k=2*np.pi*n/20.
        rate=.04-(.18*k**1.65 if n else 0.)
        out+=a*np.exp(rate*t)[:,None]*(np.ones_like(x) if n==0 else np.sin(k*x+phase))[None,:]
    return out

def prepare(system,alpha,seed,noise,linear_only):
    if system=='space':
        data,cfg,truth,counts,widths=settings('space',1,noise,seed)
        cfg=replace(cfg,progress=False,progress_de=False)
        if linear_only:cfg=replace(cfg,p_values=(0,))
        bank=build_bank(data,cfg,counts,widths,measurement_seed=measurement_seed(seed))
        cal_clean=reference_space(data.t,data.x,CALIBRATION_MODES)
        test_clean=reference_space(data.t,data.x,TEST_MODES)
    else:
        t=np.linspace(0,2,96);x=np.arange(64)*2*np.pi/64
        clean={name:modal_field(t,x,modes,alpha,BETA,COEFFICIENT,reference=True) for name,modes in MODES.items()}
        data=GridDataset(U=clean['training'],t=t,x=x,name='branch_control',truth='')
        cfg=DiscoveryConfig(alpha_grid=tuple(np.linspace(.65,1.85,47)),beta_grid=tuple(np.linspace(.5,2.3,59)),
              p_values=(0,),cmax=1,ridge=.001,spectral_riesz=True,maxiter=24,popsize=7,
              noise_percent=noise,seed=seed,progress=False,progress_de=False,
              exact_order_refit=True,exact_order_polish=True)
        bank=WeakFractionalFeatureBank(data,cfg,test_counts=(24,32),space_kind='riesz',measurement_seed=measurement_seed(seed))
        cal_clean,test_clean=clean['calibration'],clean['test']
    bank.precompute(verbose=False)
    return data,cfg,bank,cal_clean,test_clean

def run(system,alpha,seed,noise,linear_only):
    started=time.monotonic()
    data,cfg,bank,cal_clean,test_clean=prepare(system,alpha,seed,noise,linear_only)
    cal_observed=add_multiplicative_uniform_noise(cal_clean,noise,stream(seed,1))
    test_observed=add_multiplicative_uniform_noise(test_clean,noise,stream(seed,2))
    summaries=discover_temporal_branch_candidates(bank,cfg)
    candidates=[s['selected'] for s in summaries];modes=list(bank.available_alpha_modes())
    cal=CalibrationTrajectory(data.t,data.x,cal_observed,cal_clean[0].copy(),np.zeros_like(cal_clean[0]))
    internal=min(range(len(candidates)),key=lambda i:candidates[i]['val_rel_mse'])
    record=dict(system=system,seed=seed,noise_percent=noise,linear_only=linear_only or system=='control',
        primary_input_id=f'space_x1_n{noise:g}_s{seed:03}' if system=='space' else None,
        measurement_seed=measurement_seed(seed),clean_sha256=field_hash(data.U),observed_sha256=field_hash(bank.U),
        reference_alpha=alpha,branch_summaries=summaries,expected_modes=modes,
        calibration_seed=stream(seed,1),final_test_seed=stream(seed,2),
        calibration_clean_sha256=field_hash(cal_clean),calibration_observed_sha256=field_hash(cal_observed),
        test_clean_sha256=field_hash(test_clean),test_observed_sha256=field_hash(test_observed),
        initial_data='separately supplied exact initial field; explicitly prescribed zero rate',
        internal_branchwise_index=internal,calibration_selected_index=None,calibration_status='available')
    try:
        winner,errors=select_branch_by_calibration(candidates,cal,expected_modes=modes,space_kind='riesz')
        record['calibration_selected_index']=winner
    except (UnsupportedPredictionError,PredictionAccuracyError) as exc:
        record.update(calibration_status='unavailable',calibration_reason=str(exc))
        errors=[None]*len(candidates);winner=None
    rows=[]
    for i,model in enumerate(candidates):
        row={k:record[k] for k in ('system','seed','noise_percent','linear_only','reference_alpha')}
        row.update(candidate_index=i,alpha_mode=model['alpha_mode'],alpha=model['alpha'],
           p_tuple=str(model['p_tuple']),beta_tuple=str(model['beta_tuple']),coefficients=str(model['coefficients']),
           val_rel_mse=model['val_rel_mse'],calibration_error=errors[i],selected_internal_branchwise=i==internal,
           selected_calibration=i==winner,correct_branch=model['alpha_mode']==infer_alpha_mode(alpha),
           calibration_status=record['calibration_status'],test_clean_error=None,test_observed_error=None)
        if winner is not None:
            pred=predict_periodic_linear(model,data.t,data.x,test_clean[0],initial_rate=np.zeros_like(test_clean[0]))
            row['test_clean_error']=field_relative_error(pred,test_clean)
            row['test_observed_error']=field_relative_error(pred,test_observed)
        rows.append(row)
    record['candidate_results']=rows;record['elapsed_seconds']=time.monotonic()-started
    return record

def annotate_recovery(record):
    """Post-hoc recovery labels; never called by calibration or fitting."""
    rows=record['candidate_results'];alpha=record['reference_alpha']
    for row,summary in zip(rows,record['branch_summaries']):
        model=summary['selected']
        if record['system']=='space':
            truth=SimpleNamespace(expected_alpha=alpha,expected_terms=[(0,0.),(0,1.65)])
            metrics=matched_errors('synthetic_space_fractional_RD',model,truth)
        else:
            support=(model['p_tuple']==[0] or model['p_tuple']==(0,))
            eb=abs(model['beta_tuple'][0]-BETA) if support else float('nan')
            ea=abs(model['alpha']-alpha)
            metrics=dict(support_power_ok=support,e_alpha=ea,e_beta_max=eb,
                e_xi_l2=abs(model['coefficients'][0]-COEFFICIENT)/COEFFICIENT if support else float('nan'),
                operator_structure_ok=support and row['correct_branch'] and ea<=.15 and eb<=.15)
        for key in ('support_power_ok','operator_structure_ok','e_alpha','e_beta_max','e_xi_l2'):
            row[key]=metrics[key]
    best=min(r['val_rel_mse'] for r in rows)
    eligible=[i for i,r in enumerate(rows) if r['val_rel_mse']<=1.10*best]
    tie=min(eligible,key=lambda i:rows[i]['calibration_error']) if record['calibration_status']=='available' else None
    for i,row in enumerate(rows):
        row['enters_near_tie']=i in eligible
        row['selected_near_tie']=i==tie
    record['near_tie_selected_index']=tie
    return record


def summarize_candidates(rows):
    """Report eligibility denominators and test errors only on eligible runs."""
    summaries=[]
    for alpha in sorted({float(r['reference_alpha']) for r in rows}):
        group=[r for r in rows if float(r['reference_alpha'])==alpha]
        internal=[r for r in group if r['selected_internal_branchwise']]
        selected=[r for r in group if r['selected_calibration']]
        eligible_internal=[r for r in internal if r['test_clean_error'] is not None]
        near_tie=[r for r in group if r['selected_near_tie']]
        summary=dict(reference_alpha=alpha, runs=len(internal), calibration_available=len(selected),
                     internal_correct_branch=sum(r['correct_branch'] for r in internal),
                     calibration_correct_branch=sum(r['correct_branch'] for r in selected),
                     internal_complete_operator=sum(r['operator_structure_ok'] for r in internal),
                     calibration_complete_operator=sum(r['operator_structure_ok'] for r in selected),
                     internal_support_power=sum(r['support_power_ok'] for r in internal),
                     calibration_support_power=sum(r['support_power_ok'] for r in selected),
                     near_tie_correct_branch=sum(r['correct_branch'] for r in near_tie),
                     near_tie_complete_operator=sum(r['operator_structure_ok'] for r in near_tie),
                     truth_in_near_tie=sum(r['correct_branch'] and r['enters_near_tie'] for r in group))
        for label,subset in [('internal_eligible',eligible_internal),('calibrated',selected)]:
            for metric in ('test_clean_error','test_observed_error'):
                values=[r[metric] for r in subset]
                summary[label+'_'+metric+'_mean']=statistics.mean(values) if values else None
                summary[label+'_'+metric+'_std']=statistics.stdev(values) if len(values)>1 else None
        summaries.append(summary)
    return summaries


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('results/common_field'))
    cli.add_argument('--seeds',type=int,nargs='+',default=list(range(20)))
    cli.add_argument('--noise',type=float,default=5.)
    cli.add_argument('--linear-only',action='store_true');cli.add_argument('--controls',action='store_true')
    args=cli.parse_args()
    check_values(cli,args,"seeds")
    if args.noise < 0 or not np.isfinite(args.noise): cli.error("noise must be finite and nonnegative")
    environment=dict(schema_version=1,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            training_measurement_namespace=20261103,calibration_test_namespace=20261104,all_modes_required=True,
            final_test_used_for_selection=False,controls=args.controls,linear_only=args.linear_only,
            branch_protocol="separate full support sweep, elbow, pruning, exact polish and refit",
            selection="relative L2 field error on independently noised calibration trajectory")
    with output_directory(args.out):
        runs=args.out/'runs';runs.mkdir(exist_ok=True);rows=[]
        check_environment(args.out/'environment.json',environment,any(runs.glob('*.json')))
        jobs=[('control',a,s) for a in (.82,1.,1.65) for s in args.seeds] if args.controls else [('space',1.,s) for s in args.seeds]
        for system,alpha,seed in jobs:
            path=runs/f'{system}_a{alpha:g}_n{args.noise:g}_s{seed:03}.json'
            if path.exists():
                record=json.loads(path.read_text())
                if record['linear_only'] != (args.linear_only or args.controls):raise ValueError('resume library mismatch')
            else:
                record=run(system,alpha,seed,args.noise,args.linear_only);write_json(path,json_value(record))
            record=annotate_recovery(record)
            write_json(path,json_value(record))
            rows.extend(record['candidate_results'])
            print(system,alpha,seed,record['calibration_status'],record['internal_branchwise_index'],record['calibration_selected_index'],f"{record['elapsed_seconds']:.1f}s",flush=True)
        write_csv(args.out/'candidates.csv',rows)
        write_json(args.out/'summary.json',summarize_candidates(rows))
        write_json(args.out/'environment.json',environment)

if __name__=='__main__':main()
