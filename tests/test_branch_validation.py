"""Regression tests for externally calibrated, complete-branch selection."""
import numpy as np
import pytest
from scipy.special import erfcx, gamma
from branch_validation import (CalibrationTrajectory, UnsupportedPredictionError,
    discover_temporal_branch_candidates, predict_periodic_linear, select_branch_by_calibration)
from fpde_datasets import GridDataset
from pareto_fde_discovery import DiscoveryConfig
from temporal_modes import infer_alpha_mode
from weak_pareto_fde_discovery import WeakFractionalFeatureBank


def model(alpha,coefficient=-.2,beta=0.):
    return dict(alpha=alpha,alpha_mode=infer_alpha_mode(alpha),p_tuple=[0],beta_tuple=[beta],coefficients=[coefficient])


def test_half_order_propagator_has_known_erfcx_solution():
    t=np.linspace(0,5,31);x=np.arange(32)*2*np.pi/32;initial=np.cos(x)
    got=predict_periodic_linear(model(.5,-3.),t,x,initial)
    np.testing.assert_allclose(got,erfcx(3*np.sqrt(t))[:,None]*initial,atol=2e-10,rtol=2e-10)


@pytest.mark.parametrize('alpha',[.8,.999,1.,1.001,1.65])
def test_real_modes_match_independent_convergent_series(alpha):
    t=np.linspace(0,2,17);x=np.arange(16)*2*np.pi/16;initial=np.sin(2*x)
    z=-.3*t**alpha
    series=sum(z**k/gamma(alpha*k+1) for k in range(100))
    got=predict_periodic_linear(model(alpha,-.3),t,x,initial,initial_rate=np.zeros_like(x))
    np.testing.assert_allclose(got,series[:,None]*initial,rtol=3e-8,atol=3e-8)


def test_superunit_nonzero_rate_and_directional_translation():
    t=np.linspace(0,1,12);x=np.arange(32)*2*np.pi/32;initial=np.cos(x);velocity=.4*np.sin(x)
    a=1.6;z=-.2*t**a
    e1=sum(z**k/gamma(a*k+1) for k in range(80))
    e2=sum(z**k/gamma(a*k+2) for k in range(80))
    got=predict_periodic_linear(model(a),t,x,initial,initial_rate=velocity)
    np.testing.assert_allclose(got,e1[:,None]*initial+t[:,None]*e2[:,None]*velocity,atol=1e-9,rtol=1e-9)
    got=predict_periodic_linear(model(1.,.4,1.),t,x,initial,space_kind='spectral_directional')
    np.testing.assert_allclose(got,np.cos(x[None,:]+.4*t[:,None]),atol=1e-12)


def test_selection_uses_all_modes_and_calibration_only():
    t=np.linspace(0,2,24);x=np.arange(16)*2*np.pi/16;initial=np.cos(x)
    candidates=[model(.8),model(1.),model(1.5)]
    observed=predict_periodic_linear(candidates[1],t,x,initial)
    calibration=CalibrationTrajectory(t,x,observed,initial,np.zeros_like(initial))
    modes=[m['alpha_mode'] for m in candidates]
    winner,errors=select_branch_by_calibration(candidates,calibration,expected_modes=modes)
    assert winner==1 and errors[1]<1e-13
    with pytest.raises(ValueError,match='every admitted'):
        select_branch_by_calibration(candidates[:2],calibration,expected_modes=modes)
    bad=dict(candidates[2],p_tuple=[1])
    with pytest.raises(UnsupportedPredictionError,match='linear'):
        select_branch_by_calibration([*candidates[:2],bad],calibration,expected_modes=modes)
    with pytest.raises(ValueError,match='initial_rate'):
        predict_periodic_linear(candidates[2],t,x,initial)


def test_branchwise_search_retains_complete_refitted_finalists():
    t=np.linspace(0,1,24);x=np.arange(24)*2*np.pi/24
    data=GridDataset(U=np.exp(-.2*t)[:,None]*np.cos(x)[None,:],t=t,x=x,name='test',truth='')
    cfg=DiscoveryConfig(alpha_grid=(.8,.95,1.,1.05,1.2),beta_grid=(.5,1.,1.5,2.),
        p_values=(0,),cmax=1,maxiter=1,popsize=4,spectral_riesz=True,progress=False)
    bank=WeakFractionalFeatureBank(data,cfg,test_counts=(4,6),space_kind='riesz');bank.precompute(False)
    summaries=discover_temporal_branch_candidates(bank,cfg)
    assert [s['selected']['alpha_mode'] for s in summaries]==list(bank.available_alpha_modes())
    assert all(s['selected_exact_refit']['applied'] for s in summaries)
    assert all(s['support_size_progress'] and s['selected']['c']==1 for s in summaries)


def test_profile_noise_floor_includes_covariance_and_centering():
    from fractional_weak_form import caputo_l1_adjoint_tests, periodic_riesz_on_tests
    from reproduce.revision_temporal_profiles import noise_moments
    t=np.linspace(0,1,12);x=np.arange(12)*2*np.pi/12
    data=GridDataset(U=np.exp(-.2*t)[:,None]*(1+np.cos(x))[None,:],t=t,x=x,name='moments',truth='')
    cfg=DiscoveryConfig(alpha_grid=(.8,1.),beta_grid=(0.,1.,2.),p_values=(0,),progress=False)
    bank=WeakFractionalFeatureBank(data,cfg,test_counts=(3,4),space_kind='riesz')
    indices=np.array([0,2,5,7,9]);coefficients=np.array([.1,.3]);alpha=.8;beta=1.3;noise=5.
    got=noise_moments(bank,alpha,beta,coefficients,indices,noise)
    temporal=caputo_l1_adjoint_tests(bank.time_tests,t,alpha)
    spatial=periodic_riesz_on_tests(bank.space_tests,x,beta)
    target=np.kron(temporal,bank.space_tests)[indices]*data.dt*data.dx
    library=np.kron(bank.time_tests,coefficients[0]*bank.space_tests+coefficients[1]*spatial)[indices]*data.dt*data.dx
    diagonal=(.05*data.U.ravel())**2/3
    residual=target-library;centered=target-target.mean(axis=0)
    expected_residual=np.sum(residual**2*diagonal)/len(indices)
    expected_target=np.sum(centered**2*diagonal)/len(indices)
    np.testing.assert_allclose(got['fixed_coefficient_residual_noise_mse'],expected_residual,rtol=1e-12)
    np.testing.assert_allclose(got['centered_target_noise_variance'],expected_target,rtol=1e-12)
    assert got['twice_target_library_noise_covariance'] != 0.


def test_mixed_branch_calibration_supplies_rate_only_where_required():
    t=np.linspace(0,1,14);x=np.arange(16)*2*np.pi/16;initial=np.cos(x);rate=.3*np.sin(x)
    candidates=[model(.8),model(1.),model(1.6)]
    observed=predict_periodic_linear(candidates[2],t,x,initial,initial_rate=rate)
    calibration=CalibrationTrajectory(t,x,observed,initial,rate)
    winner,errors=select_branch_by_calibration(candidates,calibration,
        expected_modes=[m['alpha_mode'] for m in candidates])
    assert winner==2 and errors[2]<1e-12


def test_linear_and_field_guards_reject_invalid_inputs():
    from branch_validation import field_relative_error
    t=np.linspace(0,1,5);x=np.arange(8)*2*np.pi/8;initial=np.cos(x)
    with pytest.raises(UnsupportedPredictionError,match='linear'):
        predict_periodic_linear(dict(model(1.),p_tuple=[.5]),t,x,initial)
    with pytest.raises(ValueError,match='finite'):
        field_relative_error(np.full((5,8),np.nan),np.ones((5,8)))


def test_complex_high_precision_fallback_matches_closed_forms():
    from branch_validation import _series, _series_float, PredictionAccuracyError
    from scipy.special import erfcx
    z=np.array([-30+17j,-20-12j,0j])
    with pytest.raises(PredictionAccuracyError):
        _series_float(1.,1.,z)
    np.testing.assert_allclose(_series(1.,1.,z),np.exp(z),rtol=2e-10,atol=2e-12)
    nonzero=z[:2]
    np.testing.assert_allclose(_series(1.,2.,nonzero),np.expm1(nonzero)/nonzero,rtol=2e-10,atol=2e-12)
    zhalf=np.array([-5+3j,-4-4j])
    np.testing.assert_allclose(_series(.5,1.,zhalf),erfcx(-zhalf),rtol=2e-10,atol=2e-12)


def test_directional_cancellation_case_propagates_all_modes():
    t=np.linspace(0,1,90);x=np.arange(96)*20/96
    initial=.6+sum(a*np.sin(2*np.pi*m*x/20+phase) for m,a,phase in
                    [(2,.32,-.18),(4,.75,-.55),(7,.65,.80),(11,.24,.30)])
    candidate=model(1.0787025446962497,4.3177404924446225,1.6683849889969364)
    result=predict_periodic_linear(candidate,t,x,initial,initial_rate=np.zeros_like(x),
                                   space_kind='spectral_directional')
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result[0],initial,atol=1e-13)
    assert np.linalg.norm(result[-1]) < np.linalg.norm(initial)
