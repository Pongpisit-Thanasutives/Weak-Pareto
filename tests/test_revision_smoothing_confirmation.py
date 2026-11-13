"""Paired confirmation tests: failure accounting, frozen provenance and inputs."""
import copy
import dataclasses
import hashlib
import json
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.stats import t
from fpde_datasets import GridDataset
from reproduce import revision_smoothing_confirmation as confirmation


def fake_row(seed,arm,error,support=True,complete=True):
    return {'seed':seed,'arm':arm,'status':'completed',
        'protocol_sha256':confirmation.canonical_hash(confirmation.PROTOCOL),
        'observed_sha256':f'field-{seed}', 'final_all_row_exact_rel_l2':.03,
        'final_metrics':{'support_power_ok':support,'operator_structure_ok':complete,
            'alpha_mode_ok':True,'e_xi_max':error,'e_xi_l2':error/2,
            'e_alpha':.01,'e_beta_max':.02}}


def test_aggregate_retains_failures_and_conditions_on_joint_support():
    rows=[fake_row(100,'weak_raw',.10),fake_row(100,'strong_gaussian4',.30),
        fake_row(101,'weak_raw',.05),fake_row(101,'strong_gaussian4',99.,False,False),
        fake_row(102,'weak_raw',99.,False,False),fake_row(102,'strong_gaussian4',.50),
        fake_row(103,'weak_raw',.25),fake_row(103,'strong_gaussian4',.15)]
    result=confirmation.aggregate(rows)
    assert result['arms']['weak_raw']['support']=={'k':3,'n':4,'wilson95':confirmation.wilson_interval(3,4)}
    assert result['arms']['weak_raw']['conditional_errors']['e_xi_max']['mean']==pytest.approx(.40/3)
    assert result['arms']['strong_gaussian4']['conditional_errors']['e_xi_max']['mean']==pytest.approx(.95/3)
    paired=result['paired']
    assert paired['qualifying_seeds']==[100,103]
    assert [r['seed'] for r in paired['excluded_pairs']]==[101,102]
    assert paired['primary_e_xi_max']['n']==2
    assert paired['primary_e_xi_max']['mean']==pytest.approx(.05)
    assert paired['e_xi_max_direction_counts']=={'weak_lower':1,'strong_lower':1,'tied':0}


def test_paired_interval_matches_manual_t_and_preserves_sign():
    d=np.array([.1,.2,-.3,.4,.6])
    r=confirmation.paired_interval(d)
    half=t.ppf(.975,4)*np.std(d,ddof=1)/np.sqrt(5)
    assert r['df']==4
    np.testing.assert_allclose(r['t95_interval'],[d.mean()-half,d.mean()+half])
    assert confirmation.paired_interval([])['t95_interval'] is None
    assert confirmation.paired_interval([.2])['t95_interval'] is None
    with pytest.raises(ValueError,match='nonfinite'):
        confirmation.paired_interval([.2,np.nan])


def test_pairing_and_protocol_mismatches_are_rejected():
    rows=[fake_row(100,'weak_raw',.1),fake_row(100,'strong_gaussian4',.2)]
    for mutation,message in [(lambda r:r.update(observed_sha256='different'),'different observations'),
                             (lambda r:r.update(protocol_sha256='different'),'different frozen protocol')]:
        bad=copy.deepcopy(rows);mutation(bad[1])
        with pytest.raises(ValueError,match=message):confirmation.aggregate(bad)
    with pytest.raises(ValueError,match='complete pairs'):confirmation.aggregate(rows[:1])
    with pytest.raises(ValueError,match='duplicate'):confirmation.aggregate(rows+rows)
    bad=copy.deepcopy(rows);bad[0]['seed']=0
    with pytest.raises(ValueError,match='undeclared'):confirmation.aggregate(bad)


def test_inputs_share_one_observation_and_fixed_gaussian_boundaries(tmp_path):
    data=GridDataset(name='test',truth='',t=np.linspace(0,1,15),x=np.arange(17)/17,
        U=np.arange(255).reshape(15,17)/100+1.)
    arrays,meta,name=confirmation.prepare_inputs(data,100,tmp_path)
    np.testing.assert_array_equal(arrays['weak_input'],arrays['observed'])
    np.testing.assert_array_equal(arrays['strong_input'],gaussian_filter(
        arrays['observed'],(4,4),mode=('nearest','wrap')))
    assert meta['width_grid_steps']==4
    assert meta['boundary_time']=='edge' and meta['boundary_space']=='periodic'
    with np.load(tmp_path/name) as stored:
        np.testing.assert_array_equal(stored['weak_input'],arrays['observed'])
    again,_,_=confirmation.prepare_inputs(data,100,tmp_path)
    np.testing.assert_array_equal(again['observed'],arrays['observed'])
    bad=dataclasses.replace(data,U=data.U*1.01)
    with pytest.raises(ValueError,match='saved input differs'):
        confirmation.prepare_inputs(bad,100,tmp_path)


def test_freeze_records_zero_runs_and_refuses_changed_environment(tmp_path,monkeypatch):
    monkeypatch.setattr(confirmation,'SOURCE_FILES',('reproduce/revision_smoothing_confirmation.py',))
    sha=confirmation.source_hashes()
    manifest={'source_sha256':sha,'protocol':confirmation.PROTOCOL,'numpy':'test-version'}
    digest=confirmation.freeze_protocol(tmp_path,manifest,False)
    saved=json.loads((tmp_path/'protocol_frozen.json').read_text())
    assert saved['runs_present_at_freeze']==0
    assert saved['protocol']['seeds']==list(range(100,120))
    assert not set(saved['protocol']['seeds']) & set(range(5))
    assert saved['protocol_sha256']==digest
    snapshot=tmp_path/'source_snapshot/reproduce/revision_smoothing_confirmation.py'
    assert hashlib.sha256(snapshot.read_bytes()).hexdigest()==sha['reproduce/revision_smoothing_confirmation.py']
    confirmation.freeze_protocol(tmp_path,manifest,True)
    changed={**manifest,'numpy':'changed-version'}
    with pytest.raises(ValueError,match='Environment or protocol differs'):
        confirmation.freeze_protocol(tmp_path,changed,True)
    snapshot.write_text('tampered')
    with pytest.raises(ValueError,match='source snapshot differs'):
        confirmation.freeze_protocol(tmp_path,manifest,True)


def test_small_discovery_pair_keeps_protocol_and_exact_refit_semantics(tmp_path,monkeypatch):
    from reproduce._repro_common import _config_for
    _,cfg,truth=_config_for(confirmation.FADE,10.,100,True,weak=True)
    tt=np.linspace(0,1,31);xx=np.arange(32)*2*np.pi/32
    data=GridDataset(name='confirmation-test',truth='',t=tt,x=xx,
        U=np.exp(-tt[:,None])*(2+np.cos(xx)[None,:]))
    cfg=dataclasses.replace(cfg,alpha_grid=(.6,.9),beta_grid=(.5,2.),p_values=(0,),
        cmax=1,maxiter=1,popsize=3,auto_stop=False,noise_percent=0.,
        exact_order_refit=False,exact_order_polish=False,smooth_sigma_t=0.,smooth_sigma_x=0.)
    monkeypatch.setattr(confirmation,'configuration',lambda seed:(data,cfg,truth))
    rows=confirmation.run_seed(100,tmp_path/'inputs',confirmation.canonical_hash(confirmation.PROTOCOL))
    assert {r['arm'] for r in rows}==set(confirmation.ARMS)
    assert rows[0]['observed_sha256']==rows[1]['observed_sha256']
    assert rows[0]['input_sha256']!=rows[1]['input_sha256']
    for r in rows:
        assert r['selection_rows']==r['final_rows']
        for key in ('alpha','alpha_mode','p_tuple','beta_tuple','train_rel_mse','val_rel_mse'):
            assert r['selection'][key]==r['final'][key]
        assert r['final_all_row_exact_rel_l2']==pytest.approx(r['final']['full_data_rel_l2'])
