"""Guard the follow-up's paired inference and immutable archived implementation.

The driver deliberately imports a historical source snapshot. Run checks in a
fresh interpreter so another test cannot preload the current numerical modules.
"""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

ROOT = Path(__file__).resolve().parents[1]


def isolated(code):
    env = dict(os.environ)
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(code)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


FIXTURES = """
import copy
import numpy as np
from scipy.stats import t
from reproduce import revision_weak_nlm_followup as m

def metrics(error, support=True, complete=True):
    return dict(support_power_ok=support, operator_structure_ok=complete,
        alpha_mode_ok=True, e_xi_max=error, e_xi_l2=error,
        e_alpha=error, e_beta_max=error)

def parent(seed, error, support=True):
    return dict(observed_sha256=f'field{seed}', summary={'config':{'seed':seed}},
        final_metrics=metrics(error,support,support))

def new(seed, error, support=True, complete=True):
    return dict(seed=seed, arm=m.ARM, status='completed',
        protocol_sha256=m.canonical_hash(m.PROTOCOL),
        observed_sha256=f'field{seed}', summary={'config':{'seed':seed}},
        preprocessing={'effective_method':'nlm'},
        final_all_row_exact_rel_l2=.03,
        final_metrics=metrics(error,support,complete))

records={100:new(100,.1),101:new(101,None,False,False),
    102:new(102,.3),103:new(103,.5,True,False)}
parents={(100,'weak_raw'):parent(100,.2),
    (101,'weak_raw'):parent(101,.4),
    (102,'weak_raw'):parent(102,None,False),
    (103,'weak_raw'):parent(103,.2),
    (100,'strong_gaussian4'):parent(100,.4),
    (101,'strong_gaussian4'):parent(101,.5),
    (102,'strong_gaussian4'):parent(102,.4),
    (103,'strong_gaussian4'):parent(103,None,False)}
"""


def test_failures_count_for_recovery_but_not_as_zero_errors():
    isolated(FIXTURES + """
result=m.aggregate(records,parents)
arm=result['arms']['weak_nlm']
assert arm['support']['k']==3 and arm['support']['n']==4
assert arm['complete']['k']==2 and arm['complete']['n']==4
assert arm['support_failure_seeds']==[101]
assert arm['complete_failure_seeds']==[101,103]
assert arm['conditional_errors']['e_xi_max']['n']==3
np.testing.assert_allclose(arm['conditional_errors']['e_xi_max']['mean'],.3)
assert result['missing_seeds']==list(range(104,120))
for comparator,seeds,diffs in [('weak_raw',[100,103],[.1,-.3]),
                             ('strong_gaussian4',[100,102],[.3,.1])]:
    pair=result['paired'][comparator]
    assert pair['n_total_pairs']==4
    assert pair['qualifying_seeds']==seeds
    assert [v['seed'] for v in pair['excluded_pairs']]==[s for s in records if s not in seeds]
    d=np.array(diffs)
    half=t.ppf(.975,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d))
    np.testing.assert_allclose(pair['e_xi_max']['mean'],d.mean())
    np.testing.assert_allclose(pair['e_xi_max']['t95_interval'],[d.mean()-half,d.mean()+half])
    assert pair['e_xi_max']['n']==2 and pair['e_xi_max']['df']==1
    assert 'exploratory' in pair['status']
assert result['paired']['weak_raw']['e_xi_max_direction_counts']=={
    'nlm_lower':1,'comparator_lower':1,'tied':0}
""")


def test_rejects_unpaired_fields_changed_settings_and_nonfinite_eligible_errors():
    isolated(FIXTURES + """
def reject(call, phrase):
    try: call()
    except ValueError as error: assert phrase in str(error)
    else: raise AssertionError('invalid scientific comparison was accepted')
bad=copy.deepcopy(parents)
bad[(100,'strong_gaussian4')]['observed_sha256']='another-field'
reject(lambda:m.aggregate(records,bad),'unpaired')
for key,value in [('protocol_sha256','other-protocol'),
                  ('observed_sha256','other-field'),
                  ('summary',{'config':{'seed':999}}),
                  ('preprocessing',{'effective_method':'gaussian'})]:
    bad=copy.deepcopy(records);bad[100][key]=value
    reject(lambda:m.aggregate(bad,parents),'invalid checkpoint')
bad=copy.deepcopy(records);bad[999]=new(999,.2)
reject(lambda:m.aggregate(bad,parents),'undeclared seeds')
bad=copy.deepcopy(records);bad[100]['final_metrics']['e_xi_max']=float('nan')
reject(lambda:m.aggregate(bad,parents),'nonfinite')
assert m.aggregate({},parents)['arms']['weak_nlm']['complete']['n']==0
""")


def test_freeze_precedes_results_and_rejects_mutated_source_or_protocol():
    isolated("""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from reproduce import revision_weak_nlm_followup as m
with TemporaryDirectory() as location:
    out=Path(location)
    manifest={'numerical_source_sha256':{},'test_version':'original'}
    m.freeze(out,manifest,False)
    saved=json.loads((out/'protocol_frozen.json').read_text())
    assert saved['runs_present_at_freeze']==0
    assert saved['protocol']['seeds']==list(range(100,120))
    assert saved['protocol']['denoiser']['fallback_permitted'] is False
    assert 'exploratory' in saved['protocol']['status']
    m.freeze(out,manifest,True)
    try: m.freeze(out,{**manifest,'test_version':'changed'},True)
    except ValueError as error: assert 'Environment or protocol differs' in str(error)
    else: raise AssertionError('changed protocol accepted')
    snapshot=out/'source_snapshot/reproduce/revision_weak_nlm_followup.py'
    assert snapshot.read_bytes()==Path(m.__file__).read_bytes()
    snapshot.write_text('changed source')
    try: m.freeze(out,manifest,True)
    except ValueError as error: assert 'source snapshot changed' in str(error)
    else: raise AssertionError('changed frozen source accepted')
""")


def test_fresh_process_uses_frozen_numerical_modules_and_original_pairing():
    isolated("""
from pathlib import Path
from reproduce import revision_weak_nlm_followup as m
import denoising, pareto_fde_discovery, weak_pareto_fde_discovery
import revision_smoothing, revision_smoothing_confirmation
for module in (denoising,pareto_fde_discovery,weak_pareto_fde_discovery,
               revision_smoothing,revision_smoothing_confirmation):
    assert Path(module.__file__).resolve().is_relative_to(m.SNAPSHOT.resolve())
parents=m.parent_records()
assert len(parents)==40
for seed in m.SEEDS:
    weak=parents[(seed,'weak_raw')]
    strong=parents[(seed,'strong_gaussian4')]
    assert weak['observed_sha256']==strong['observed_sha256']
    config=weak['summary']['config']
    assert config['seed']==seed
    assert config['noise_percent']==config['smooth_sigma_t']==config['smooth_sigma_x']==0
    assert not config['exact_order_polish'] and not config['exact_order_refit']
""")
