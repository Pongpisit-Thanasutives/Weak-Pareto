"""Independent-noise and matched-field checks for the challenging Riesz case."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from fpde_datasets import add_multiplicative_uniform_noise
from reproduce.revision_two_term_riesz import DATASET, build_case
from reproduce._repro_common import matched_errors
from weak_pareto_fde_discovery import WeakFractionalFeatureBank


def test_two_settings_receive_one_identical_independent_noise_draw():
    default=build_case('default',3)
    adjusted=build_case('adjusted',3)
    clean,observed,cfg,_,meta=default
    np.testing.assert_array_equal(observed.U,adjusted[1].U)
    assert meta['noisy_sha256']==adjusted[4]['noisy_sha256']
    assert cfg.seed==adjusted[2].seed==3
    assert cfg.noise_percent==adjusted[2].noise_percent==0
    assert adjusted[2].p_values==(0,)
    assert adjusted[2].selection=='aic'
    expected=add_multiplicative_uniform_noise(clean.U,10,meta['measurement_seed'])
    np.testing.assert_array_equal(observed.U,expected)
    assert not np.array_equal(observed.U,add_multiplicative_uniform_noise(clean.U,10,3))
    bank=WeakFractionalFeatureBank(observed,cfg,test_budget='paper')
    np.testing.assert_array_equal(bank.U,observed.U)
    with pytest.raises(ValueError,match='Unknown'):
        build_case('incorrect',3)


def test_two_term_archive_and_unchanged_ade_rows_are_consistent():
    reference=Path(__file__).resolve().parents[1]/'reproduce'/'reference_results'
    archive=reference/'primary_two_term_riesz'
    records=[json.loads(p.read_text()) for p in (archive/'runs').glob('*.json')]
    assert len(records)==10
    assert {(r['setting'],r['seed']) for r in records}=={(s,i) for s in ('default','adjusted') for i in range(5)}
    truth=build_case('default',0)[3]
    for record in records:
        metrics=matched_errors(DATASET,record['selected'],truth)
        for key in ('support_power_ok','operator_structure_ok','alpha_mode_ok'):
            assert metrics[key]==record['metrics'][key]
    summary=list(csv.DictReader((archive/'table_appendix.csv').open()))
    for setting in ('default','adjusted'):
        group=[r for r in records if r['setting']==setting]
        row=next(r for r in summary if r['benchmark']=='Two-term Riesz' and r['regime']==setting)
        assert int(row['support_power_recovery'])==sum(r['metrics']['support_power_ok'] for r in group)
        assert int(row['operator_structure_recovery'])==sum(r['metrics']['operator_structure_ok'] for r in group)
    provenance=json.loads((archive/'ade_provenance.json').read_text())
    source=reference/provenance['ade_source']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==provenance['ade_source_sha256']
    original=[r for r in csv.DictReader(source.open()) if r['benchmark']=='ADE']
    assert original==provenance['ade_rows_unchanged']
    assert original==[r for r in summary if r['benchmark']=='ADE']
