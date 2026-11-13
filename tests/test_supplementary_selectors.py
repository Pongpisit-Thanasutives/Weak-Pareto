"""Verify finite-grid enumeration against direct candidate fits."""
from dataclasses import replace
from itertools import product
import numpy as np
import pytest

from pareto_fde_discovery import DiscoveryConfig, ParetoFDEOptimizer
from supplementary_selectors import ExhaustiveTwoTermGridOptimizer, stability_consensus


class ToyBank:
    beta_grid = np.array([0., .7, 1.4, 2.])
    alpha_grid = np.array([.6, .9])
    z = np.linspace(-.9, 1.2, 30)

    def available_alpha_modes(self):
        return ['fractional_subunit']

    def alpha_grid_for_mode(self, mode):
        return self.alpha_grid

    def target(self, alpha, alpha_mode=None):
        return np.sin(1.3*self.z) + .2*self.z**2 + .05*alpha*self.z**3

    def library(self, powers, betas):
        return np.column_stack([(1+self.z)**p * np.cos((b+.1)*self.z)
                                for p, b in zip(powers, betas)])


@pytest.mark.parametrize('powers', [(0,), (0,0), (0,1)])
def test_exhaustive_grid_matches_direct_enumeration(powers):
    bank = ToyBank()
    cfg = DiscoveryConfig(cmax=2, ridge=.001, p_values=(0,1), exact_order_polish=False)
    tr, va = np.arange(20), np.arange(20,30)
    opt = ExhaustiveTwoTermGridOptimizer(bank, tr, va, cfg)
    direct = ParetoFDEOptimizer(bank,tr,va,cfg)
    candidates = []
    for alpha, betas in product(bank.alpha_grid, product(opt.grid, repeat=len(powers))):
        if len(powers)==2 and powers[0]==powers[1] and betas[0]>=betas[1]:
            continue
        model = direct.evaluate(alpha,powers,betas,alpha_mode='fractional_subunit')
        candidates.append((model.objective+direct.duplicate_penalty(powers,betas),model))
    expected = min(candidates,key=lambda item:item[0])[1]
    actual = opt.optimize_fixed_pattern(powers,seed=0)
    assert actual.alpha == expected.alpha
    assert actual.beta_tuple == expected.beta_tuple
    np.testing.assert_allclose(actual.coefficients,expected.coefficients,rtol=1e-12)
    assert opt.evaluated_subsets==len(candidates)


def test_consensus_preserves_identity_and_uses_modal_structure():
    bank = ToyBank()
    cfg = DiscoveryConfig(cmax=2)
    opt = ParetoFDEOptimizer(bank,np.arange(20),np.arange(20,30),cfg)
    a = opt.evaluate(.7,(0,0),(0.,1.4),alpha_mode='fractional_subunit')
    b = replace(a,alpha=.8,beta_tuple=(0.,1.6))
    c = replace(a,beta_tuple=(.03,1.5),val_rel_mse=1e-10)
    template,alpha,betas,votes = stability_consensus([a,b,c])
    assert votes['winning_votes']==2
    assert alpha==pytest.approx(.75)
    assert betas==pytest.approx((0.,1.5))
    assert template.p_tuple==(0,0)


def test_exhaustive_rejects_unsupported_cap():
    with pytest.raises(ValueError,match='cmax'):
        ExhaustiveTwoTermGridOptimizer(ToyBank(),np.arange(20),np.arange(20,30),DiscoveryConfig(cmax=3))


def test_family_selection_uses_common_observations_and_rejects_invalid_candidate():
    from branch_validation import CalibrationTrajectory, predict_periodic_linear, UnsupportedPredictionError
    from supplementary_selectors import select_family_by_calibration
    t = np.linspace(0., .4, 10)
    x = np.arange(32)*2*np.pi/32
    initial = np.cos(x)+.3*np.sin(3*x)
    model = dict(alpha=1.,alpha_mode='integer',p_tuple=[0],beta_tuple=[1.5],coefficients=[.2])
    observed = predict_periodic_linear(model,t,x,initial,space_kind='riesz')
    calibration = CalibrationTrajectory(t,x,observed,initial,np.zeros_like(x))
    result = select_family_by_calibration({'riesz':model,'spectral_directional':model},calibration)
    assert result['selected_family']=='riesz'
    assert result['ranking'][0]['observed_error'] < 1e-12
    with pytest.raises(UnsupportedPredictionError):
        select_family_by_calibration({'riesz':model,'spectral_directional':dict(model,p_tuple=[1])},calibration)


def test_exhaustive_rejects_nonfinite_data_instead_of_ranking_nan():
    class InvalidBank(ToyBank):
        def target(self, alpha, alpha_mode=None):
            return np.full(30, np.nan)
    opt = ExhaustiveTwoTermGridOptimizer(InvalidBank(),np.arange(20),np.arange(20,30),DiscoveryConfig(cmax=2))
    with pytest.raises(ValueError,match='finite targets'):
        opt.optimize_fixed_pattern((0,),seed=0)


def test_family_order_errors_are_conditioned_on_correct_family():
    from reproduce.revision_additional_selectors import aggregate
    metrics = dict(support_power_ok=True,operator_structure_ok=False,
                   e_alpha=.3,e_beta_max=.2,e_xi_l2=.1,full_data_rel_l2=.02)
    row = dict(noise=10.,family_correct=False,metrics=metrics)
    summary = aggregate([row],'family')[0]
    assert summary['support']==1
    assert summary['errors_n']==0
    assert summary['e_alpha'] is None
    assert summary['family_correct']==0


def test_exhaustive_rejects_alpha_dependent_rhs_integral_form():
    bank = ToyBank()
    bank.time_form = 'caputo_integral'
    with pytest.raises(ValueError,match='alpha-independent'):
        ExhaustiveTwoTermGridOptimizer(bank,np.arange(20),np.arange(20,30),DiscoveryConfig(cmax=2))


def test_family_selector_ignores_superunit_only_rate_for_integer_candidates():
    from branch_validation import CalibrationTrajectory, predict_periodic_linear
    from supplementary_selectors import select_family_by_calibration
    t = np.linspace(0.,.2,8)
    x = np.arange(16)*2*np.pi/16
    initial = np.cos(x)
    model = dict(alpha=1.,alpha_mode='integer',p_tuple=[0],beta_tuple=[1.5],coefficients=[.2])
    observed = predict_periodic_linear(model,t,x,initial,space_kind='riesz')
    # The calibration can supply a nonzero rate needed by a superunit candidate;
    # it is not a boundary condition for integer or subunit candidate models.
    calibration = CalibrationTrajectory(t,x,observed,initial,np.sin(x))
    result = select_family_by_calibration({'riesz':model,'spectral_directional':model},calibration)
    assert result['selected_family']=='riesz'


def test_exhaustive_honors_positive_order_threshold_before_ranking():
    bank = ToyBank()
    cfg = DiscoveryConfig(cmax=2,beta_min_positive=1.1,ridge=.001)
    opt = ExhaustiveTwoTermGridOptimizer(bank,np.arange(20),np.arange(20,30),cfg)
    np.testing.assert_array_equal(opt.grid,[0.,1.4,2.])
    candidates=[]
    for alpha,betas in product(bank.alpha_grid,product(opt.grid,repeat=2)):
        if betas[0]>=betas[1]:
            continue
        model=opt.evaluate(alpha,(0,0),betas,alpha_mode='fractional_subunit')
        candidates.append((model.objective+opt.duplicate_penalty((0,0),betas),model))
    expected=min(candidates,key=lambda item:item[0])[1]
    actual=opt.optimize_fixed_pattern((0,0),seed=0)
    assert actual.alpha==expected.alpha
    assert actual.beta_tuple==expected.beta_tuple
    np.testing.assert_allclose(actual.coefficients,expected.coefficients)


def test_exhaustive_rejects_impossible_distinct_subset_after_snapping():
    opt=ExhaustiveTwoTermGridOptimizer(ToyBank(),np.arange(20),np.arange(20,30),
                                      DiscoveryConfig(cmax=2,beta_min_positive=3.))
    with pytest.raises(ValueError,match='two distinct'):
        opt.optimize_fixed_pattern((0,0),seed=0)


def test_exhaustive_reports_numerically_singular_small_ridge():
    class DuplicateColumns(ToyBank):
        def library(self,powers,betas):
            return np.ones((30,len(powers)))
    opt=ExhaustiveTwoTermGridOptimizer(DuplicateColumns(),np.arange(20),np.arange(20,30),
                                      DiscoveryConfig(cmax=2,ridge=1e-30))
    with pytest.raises(ArithmeticError,match='singular'):
        opt.optimize_fixed_pattern((0,0),seed=0)


def test_coincident_even_integer_families_are_flagged_as_indistinguishable():
    from branch_validation import CalibrationTrajectory, predict_periodic_linear
    from supplementary_selectors import select_family_by_calibration
    t=np.linspace(0.,.2,8)
    x=np.arange(16)*2*np.pi/16
    initial=np.cos(x)
    model=dict(alpha=1.,alpha_mode='integer',p_tuple=[0],beta_tuple=[2.],coefficients=[.2])
    observed=predict_periodic_linear(model,t,x,initial,space_kind='riesz')
    result=select_family_by_calibration({'riesz':model,'spectral_directional':model},
        CalibrationTrajectory(t,x,observed,initial))
    assert result['numerical_tie']
    assert result['score_gap'] <= 1e-8
