"""Scientific safeguards for the primary Riesz protocol and ambiguity export."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from identity_ambiguity import compare_identity_alternative
from reproduce.revision_independent_noise import measurement_seed
from reproduce.revision_primary_riesz import cohort_jobs
from reproduce.revision_riesz import build_bank, field_hash, record_bank, settings
from reproduce._repro_common import matched_errors


def test_primary_cohort_has_exactly_the_declared_conditions():
    jobs=cohort_jobs(Path('unused'))
    assert len(jobs)==220
    assert len(set(jobs))==220
    assert sum(job[2]==0 for job in jobs)==20
    assert sum(job[2]==5 for job in jobs)==80
    assert sum(job[2] in (2,10) for job in jobs)==120
    assert all(job[1]==1 for job in jobs if job[2]==2)


def test_record_reconstruction_honors_separate_measurement_seed():
    data,cfg,_,counts,widths=settings('space',1,5,3)
    bank=build_bank(data,cfg,counts,widths,measurement_seed=measurement_seed(3))
    record=dict(system='space',factor=1,noise=5,seed=3,measurement_seed=measurement_seed(3),
                grid=list(data.U.shape),horizon=float(data.t[-1]),tests=list(counts),widths=list(widths),
                engine='explicit',spatial_family='riesz',clean_sha256=field_hash(data.U),noisy_sha256=field_hash(bank.U))
    reconstructed,provenance=record_bank(record)
    assert provenance['bitwise_field_match']
    np.testing.assert_array_equal(reconstructed.U,bank.U)
    record['measurement_seed']=3
    with pytest.raises(ValueError,match='hashes differ'):
        record_bank(record)
    record['measurement_seed']=measurement_seed(3)
    model=dict(alpha=1.,alpha_mode='integer',p_tuple=[0,0],beta_tuple=[0.,1.65],coefficients=[.04,.18])
    target=bank.target_exact(1.,'integer')
    design=bank.library_exact(1.,model['p_tuple'],model['beta_tuple'],'integer')
    model['full_data_rel_l2']=float(np.linalg.norm(target-design@model['coefficients'])/(np.linalg.norm(target)+1e-14))
    record['selected']=model
    record['clean_sha256']='different-platform-bytes'
    _, replay=record_bank(record,allow_platform_roundoff=True)
    assert not replay['bitwise_field_match']
    assert replay['replayed_exact_residual']==pytest.approx(model['full_data_rel_l2'])
    record['measurement_seed']=3
    with pytest.raises(ValueError,match='does not replay'):
        record_bank(record,allow_platform_roundoff=True)


class FakeBank:
    """A positive Riesz column approaches minus identity on mean-zero data."""
    space_kind='riesz'
    def __init__(self,delta=.005):
        x=np.linspace(-1.,1.,80)
        self.identity=np.sin(3*x)
        self.other=x*x
        self.low=-self.identity+delta*np.cos(7*x)
        self.target=.3*self.identity+.8*self.other
    def target_exact(self,alpha,mode):
        return self.target
    def library_exact(self,alpha,powers,orders,mode):
        return np.column_stack([self.identity if b==0 else (self.low if b<.5 else self.other) for b in orders])


def test_ambiguity_export_has_train_only_scores_and_full_equation():
    bank=FakeBank(); tr=np.arange(60); va=np.arange(60,80)
    model=dict(alpha=.8,alpha_mode='fractional_subunit',p_tuple=[0,0],beta_tuple=[.1,1.5])
    result=compare_identity_alternative(bank,model,tr,va,1e-3)
    assert result['ambiguous']
    assert result['identity_refit']['beta_tuple']==[0.,1.5]
    assert len(result['identity_refit']['coefficients'])==2
    assert 'R_x^1.5' in result['identity_refit']['equation']
    X=bank.library_exact(.8,[0,0],[0,1.5],'fractional_subunit')
    expected=np.mean((bank.target[va]-X[va]@np.array(result['training_coefficients'][1]))**2)/(np.var(bank.target[va])+1e-14)
    assert result['identity_substitution_score']==pytest.approx(expected)
    strict=compare_identity_alternative(bank,model,tr,va,1e-3,min_abs_correlation=1.)
    assert not strict['ambiguous']
    assert model['beta_tuple']==[.1,1.5]


def test_ambiguity_does_not_change_unrelated_supports_or_accept_invalid_controls():
    model=dict(alpha=.8,alpha_mode='fractional_subunit',p_tuple=[0,1],beta_tuple=[.1,1.5])
    assert compare_identity_alternative(FakeBank(),model,np.arange(60),np.arange(60,80),.001) is None
    with pytest.raises(ValueError,match='correlation'):
        compare_identity_alternative(FakeBank(),model,np.arange(60),np.arange(60,80),.001,min_abs_correlation=1.1)
    bank=FakeBank()
    bank.space_kind='spectral_directional'
    with pytest.raises(ValueError,match='Riesz'):
        compare_identity_alternative(bank,model,np.arange(60),np.arange(60,80),.001)


def test_zero_ridge_handles_a_degenerate_one_mode_design():
    bank=FakeBank(delta=0.)
    bank.other=bank.identity.copy()
    bank.target=1.1*bank.identity
    model=dict(alpha=.8,alpha_mode='fractional_subunit',p_tuple=[0,0],beta_tuple=[.1,1.5])
    result=compare_identity_alternative(bank,model,np.arange(60),np.arange(60,80),0.)
    for key in ('positive_refit','identity_refit'):
        assert np.isfinite(result[key]['coefficients']).all()
        assert result[key]['spatial_family']=='riesz'


def test_primary_archive_cohorts_seeds_metrics_and_reuse_provenance():
    reference=Path(__file__).resolve().parents[1]/'reproduce'/'reference_results'
    archive=reference/'primary_riesz'
    records=[json.loads(p.read_text()) for p in (archive/'runs').glob('*.json')]
    expected={(job[0],job[1],job[2],job[3]) for job in cohort_jobs(Path('unused'))}
    assert {(r['system'],r['factor'],r['noise'],r['seed']) for r in records}==expected
    assert len(records)==220
    systems={'space':'synthetic_space_fractional_RD','time_space':'synthetic_time_space_fractional_RD'}
    truths={s:settings(s,1,0,0)[2] for s in systems}
    for record in records:
        expected_seed=measurement_seed(record['seed']) if record['noise'] else None
        assert record.get('measurement_seed')==expected_seed
        metric=matched_errors(systems[record['system']],record['selected'],truths[record['system']])
        for key in ('support_power_ok','operator_structure_ok','alpha_mode_ok'):
            assert metric[key]==record['metrics'][key]
    for row in csv.DictReader((archive/'summary.csv').open()):
        group=[r for r in records if r['system']==row['system'] and r['factor']==int(row['factor']) and r['noise']==float(row['noise'])]
        assert int(row['n'])==len(group)
        for key in ('support_power_ok','operator_structure_ok','alpha_mode_ok'):
            assert int(row[key])==sum(r['metrics'][key] for r in group)
    reused=json.loads((archive/'reused_reference_provenance.json').read_text())
    assert len(reused)==100
    for row in reused:
        data=(archive/'runs'/row['file']).read_bytes()
        assert data==(reference/row['source']).read_bytes()
        assert hashlib.sha256(data).hexdigest()==row['sha256']
    replay=json.loads((archive/'diagnostics'/'field_replay_validation.json').read_text())
    assert len(replay)==220
    for row in replay:
        if not row['bitwise_field_match']:
            assert abs(row['archived_exact_residual']-row['replayed_exact_residual'])<2e-13
