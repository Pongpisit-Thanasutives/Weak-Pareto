"""Independent checks of pairing, denoiser identity, and exact refit semantics."""
import builtins
import dataclasses
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import denoising
from denoising import DenoiseConfig, denoise_spacetime_field, estimate_noise_sigma
from fpde_datasets import GridDataset
from fpde_derivatives import caputo_l1_time, spectral_space_derivative
from pareto_fde_discovery import DiscoveryConfig
from reproduce.revision_smoothing import (
    ARMS, array_hash, smooth_observation, distortion_diagnostics,
    pointwise_exact_bank, exact_refit, all_row_residual,
)


def test_multiplicative_noise_calibration_includes_nonzero_mean():
    observed = np.full((7, 9), 4.)
    rho = .1
    expected = rho*4/np.sqrt(3*(1+rho*rho/3))
    assert estimate_noise_sigma(observed, 10.) == pytest.approx(expected)
    shifted = observed + np.arange(9)
    assert estimate_noise_sigma(shifted, 10.) == pytest.approx(
        rho*np.sqrt(np.mean(shifted**2)/(3*(1+rho*rho/3))))


def test_gaussian_arms_share_boundary_rule_and_are_deterministic():
    observed = np.random.default_rng(12).normal(size=(25, 41))
    before = array_hash(observed)
    for arm in ARMS[:-1]:
        width = int(arm.removeprefix('gaussian'))
        weak_input, _ = smooth_observation(observed, arm)
        strong_input, _ = smooth_observation(observed, arm)
        expected = observed if width == 0 else gaussian_filter(
            observed, (width, width), mode=('nearest', 'wrap'))
        np.testing.assert_array_equal(weak_input, strong_input)
        np.testing.assert_array_equal(weak_input, expected)
    assert array_hash(observed) == before


def test_nlm_is_real_backend_with_declared_boundary_halo():
    pytest.importorskip('skimage.restoration')
    observed = np.random.default_rng(9).normal(size=(21, 29)) + 3
    sigma = estimate_noise_sigma(observed, 10.)
    actual, metadata = smooth_observation(observed, 'nlm', sigma_abs=sigma)
    padded = np.pad(np.pad(observed, ((8, 8), (0, 0)), mode='edge'),
        ((0, 0), (8, 8)), mode='wrap')
    expected, _ = denoise_spacetime_field(padded, config=DenoiseConfig(
        method='nlm', sigma=sigma, clip_percentiles=(0.,100.), preserve_mean=False))
    expected = expected[8:-8, 8:-8]
    expected += observed.mean()-expected.mean()
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1e-14)
    assert metadata['effective_method'] == 'nlm'
    assert metadata['backend'] == 'skimage.restoration.denoise_nl_means'
    assert not metadata['fallback_reason']
    assert actual.mean() == pytest.approx(observed.mean())
    assert not np.allclose(actual, gaussian_filter(observed,1.,mode=('nearest','wrap')))


def test_nlm_cannot_silently_fall_back_when_backend_missing(monkeypatch):
    original_import = builtins.__import__
    def unavailable(name, *args, **kwargs):
        if name.startswith('skimage'):
            raise ImportError('deliberately missing backend')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', unavailable)
    with pytest.raises(ImportError, match='deliberately missing backend'):
        smooth_observation(np.ones((15, 17)), 'nlm', sigma_abs=.1)


def test_noiseless_distortion_uses_clean_filter_not_noisy_error():
    x = np.arange(41)
    clean = np.tile(3+np.sin(2*np.pi*x/41), (21,1))
    noisy = clean*(1+.1*np.random.default_rng(42).uniform(-1,1,clean.shape))
    sigma = estimate_noise_sigma(noisy, 10.)
    for arm in ('gaussian0','gaussian4'):
        smoothed, _ = smooth_observation(noisy, arm)
        diagnostic = distortion_diagnostics(clean,noisy,smoothed,arm,sigma)
        clean_filtered, _ = smooth_observation(clean,arm)
        expected = np.linalg.norm(clean_filtered-clean)/np.linalg.norm(clean)
        assert diagnostic['noiseless_filter_distortion_rel_l2'] == pytest.approx(expected)
        if arm == 'gaussian0':
            assert expected == 0.
            assert diagnostic['denoised_rel_l2'] > 0.


def test_pointwise_refit_uses_exact_orders_and_all_valid_rows():
    t = np.linspace(0,1,31)
    x = np.arange(32)*2*np.pi/32
    U = np.exp(-t[:,None])*(2+np.cos(x)[None,:])
    data = GridDataset(name='refit-test', t=t, x=x, U=U, truth='test')
    cfg = DiscoveryConfig(alpha_grid=(.6,.9), beta_grid=(.3,1.9), trim_t=2,
        trim_x=0, noise_percent=0., backend='spectral_l1', spectral_riesz=False,
        power_mode='positive')
    selected = {'alpha': .783, 'alpha_mode':'fractional_subunit', 'p_tuple':[0],
        'beta_tuple':[1.653], 'coefficients':[123.], 'c':1}
    bank = pointwise_exact_bank(data,cfg,selected)
    y = caputo_l1_time(U,.783,data.dt)[2:-2].ravel()
    X = spectral_space_derivative(U,1.653,data.Lx,riesz=False)[2:-2].ravel()[:,None]
    np.testing.assert_allclose(bank.target(.783,alpha_mode='fractional_subunit'),y)
    np.testing.assert_allclose(bank.library([0],[1.653]),X)
    scale = np.linalg.norm(X,axis=0)
    Xn = X/scale
    expected = np.linalg.solve(Xn.T@Xn+cfg.ridge*np.eye(1),Xn.T@y)/scale
    final = exact_refit(bank,selected,cfg.ridge)
    np.testing.assert_allclose(final['coefficients'],expected)
    residual,n = all_row_residual(bank,final,exact=True)
    assert n == X.shape[0]
    assert final['full_data_rel_l2'] == pytest.approx(residual)
    assert selected['coefficients'] == [123.]


def test_driver_pairs_exact_same_input_and_disables_extra_smoothing(monkeypatch, tmp_path):
    import reproduce.revision_smoothing as sweep
    from reproduce._repro_common import _config_for
    _, cfg, truth = _config_for(sweep.FADE,10.,0,True,weak=True)
    t = np.linspace(0,1,31)
    x = np.arange(32)*2*np.pi/32
    U = np.exp(-t[:,None])*(2+np.cos(x)[None,:])
    data = GridDataset(name='paired-test', t=t, x=x, U=U, truth='test')
    cfg = dataclasses.replace(cfg, alpha_grid=(.6,.9),beta_grid=(.5,2.),
        p_values=(0,),cmax=1,maxiter=1,popsize=3,auto_stop=False)
    monkeypatch.setattr(sweep,'_config_for',lambda *args,**kwargs:(data,cfg,truth))
    seen = {}
    strong,weak = sweep.run_pareto_discovery,sweep.build_weak_candidate_library
    def capture_strong(d,c,**kwargs):
        seen['strong'] = array_hash(d.U)
        assert c.noise_percent == c.smooth_sigma_t == c.smooth_sigma_x == 0
        assert not c.exact_order_polish and not c.exact_order_refit
        return strong(d,c,**kwargs)
    def capture_weak(d,c,**kwargs):
        seen['weak'] = array_hash(d.U)
        assert c.noise_percent == c.smooth_sigma_t == c.smooth_sigma_x == 0
        assert not c.exact_order_polish and not c.exact_order_refit
        return weak(d,c,**kwargs)
    monkeypatch.setattr(sweep,'run_pareto_discovery',capture_strong)
    monkeypatch.setattr(sweep,'build_weak_candidate_library',capture_weak)
    rows = sweep.run_pair(0,'gaussian2',tmp_path/'inputs')
    assert seen['strong'] == seen['weak']
    assert rows[0]['denoised_input_sha256'] == rows[1]['denoised_input_sha256'] == seen['strong']
    assert rows[0]['noisy_input_sha256'] == rows[1]['noisy_input_sha256']
    for row in rows:
        assert row['selection_rows'] == row['final_rows']
        assert row['selection']['alpha'] == row['final']['alpha']
        assert row['selection']['beta_tuple'] == row['final']['beta_tuple']
        assert row['selection']['val_rel_mse'] == row['final']['val_rel_mse']


def test_nlm_noiseless_distortion_keeps_observed_sigma(monkeypatch):
    import reproduce.revision_smoothing as sweep
    clean = np.arange(60,dtype=float).reshape(6,10)+1.
    observed = clean*1.02
    sigma = estimate_noise_sigma(observed,10.)
    calls = []
    def record(field,arm,*,sigma_abs=None):
        calls.append((field.copy(),arm,sigma_abs))
        return field+0.2, {'effective_method':'nlm'}
    monkeypatch.setattr(sweep,'smooth_observation',record)
    result = sweep.distortion_diagnostics(clean,observed,observed,'nlm',sigma)
    np.testing.assert_array_equal(calls[0][0],clean)
    assert calls[0][1:] == ('nlm',sigma)
    assert result['noiseless_filter_distortion_rel_l2'] == pytest.approx(
        np.linalg.norm(np.full_like(clean,.2))/np.linalg.norm(clean))


def test_explicit_wavelet_cannot_masquerade_as_gaussian(monkeypatch):
    original_import = builtins.__import__
    def unavailable(name,*args,**kwargs):
        if name.startswith('skimage'):
            raise ImportError('wavelet backend deliberately absent')
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',unavailable)
    with pytest.raises(ImportError,match='wavelet backend deliberately absent'):
        denoise_spacetime_field(np.ones((15,17)),config=DenoiseConfig(
            method='wavelet',sigma=.1))


def test_hybrid_fallback_records_actual_gaussian_backend(monkeypatch):
    original_import = builtins.__import__
    def unavailable(name,*args,**kwargs):
        if name.startswith('skimage'):
            raise ImportError('wavelet backend deliberately absent')
        if name=='bm3d':
            raise ImportError('BM3D backend deliberately absent')
        return original_import(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',unavailable)
    observed = np.arange(255,dtype=float).reshape(15,17)/255
    result,metadata = denoise_spacetime_field(observed,config=DenoiseConfig(
        method='bm3d_or_wavelet',sigma=.1,transform='none',
        clip_percentiles=(0,100),preserve_mean=False))
    np.testing.assert_allclose(result,denoising._denoise_gaussian(observed,.1))
    assert metadata['effective_method']=='gaussian_fallback_for_bm3d_or_wavelet'
    assert 'BM3D backend deliberately absent' in metadata['fallback_reason']
    assert 'wavelet backend deliberately absent' in metadata['fallback_reason']
