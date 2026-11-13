"""Regression tests for public operator choices, branch bounds and portable equations."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from dataset_configs import dataset_candidate_config
from fpde_datasets import GridDataset
from fpde_derivatives import integer_time_derivative
from pareto_fde_discovery import DiscoveryConfig, FractionalFeatureBank, PDEModel, term_contribution_ratios
from selected_fde_io import save_selected_fde
from temporal_modes import available_alpha_modes, branch_grid
from weak_pareto_fde_discovery import (
    WeakFractionalFeatureBank, _polish_selected_orders_exact, fit_coefficients_for_structure,
    weak_operator_kinds_for_config,
)


def _data():
    t = np.linspace(0, 1, 14)
    x = np.linspace(0, 1, 11, endpoint=False)
    U = (1 + t[:, None] ** 2) * (3 + x[None, :])
    return GridDataset(U, t, x, "test", "")


def _model(betas=(0.0, 0.8)):
    return PDEModel(c=len(betas), alpha=1.0, p_tuple=(0,) * len(betas), beta_tuple=betas,
                    coefficients=np.ones(len(betas)), train_mse=0, val_mse=0, train_rel_mse=0,
                    val_rel_mse=0, aic=0, bic=0, objective=0, n_train=4, n_val=2)


@pytest.mark.parametrize("bank_cls", [FractionalFeatureBank, WeakFractionalFeatureBank])
def test_fixed_fractional_order_and_legacy_single_branch(bank_cls):
    cfg = DiscoveryConfig(alpha_grid=(0.8,), beta_grid=(1.0,), branch_aware_time=False, trim_x=0, trim_t=0)
    bank = bank_cls(_data(), cfg)
    bank.precompute(False)
    assert bank.available_alpha_modes() == ("fractional_subunit",)
    assert np.array_equal(bank.target(0.8), bank.time_bank[0], equal_nan=True)
    with pytest.raises(ValueError, match="belongs to"):
        bank.target(0.8, alpha_mode="integer")
    with pytest.raises(ValueError, match="branch_aware_time"):
        bank_cls(_data(), replace(cfg, alpha_grid=(0.8, 1.1)))


@pytest.mark.parametrize("bank_cls", [FractionalFeatureBank, WeakFractionalFeatureBank])
def test_excluded_grid_node_retained_only_for_compatibility(bank_cls):
    bank = bank_cls(_data(), DiscoveryConfig(alpha_grid=(0.9995, 1.0), beta_grid=(1,), trim_x=0, trim_t=0))
    bank.precompute(False)
    assert bank.available_alpha_modes() == ("integer",)
    np.testing.assert_array_equal(bank.time_bank[0], bank._target_direct(0.9995))
    with pytest.raises(ValueError, match="outside"):
        bank.target(0.9995)


def test_closed_branch_bounds_and_gap_only_interval():
    assert available_alpha_modes((0.999, 1.001)) == ("fractional_subunit", "integer", "fractional_superunit")
    np.testing.assert_array_equal(branch_grid((0.999, 1.001), "fractional_subunit"), [0.999])
    np.testing.assert_array_equal(branch_grid((0.999, 1.001), "fractional_superunit"), [1.001])
    with pytest.raises(ValueError, match="no admissible"):
        available_alpha_modes((0.9992, 0.9995))


@pytest.mark.parametrize("side", ["left", "right", "symmetric"])
def test_custom_spatial_caputo_annihilates_affine_fields(side):
    cfg = DiscoveryConfig(backend="regularized", regularized_space_side=side, beta_grid=(1.4,),
                          regularized_space_kind="caputo", alpha_grid=(1.0,))
    bank = WeakFractionalFeatureBank(_data(), cfg)
    assert bank.space_kind == "caputo"
    for p in (0, 1):
        np.testing.assert_allclose(bank.library_exact(1., (p,), (1.4,)), 0., atol=3e-13)
    ade = dataset_candidate_config("paper_ADE_Convection_diffusion")
    assert weak_operator_kinds_for_config(ade) == ("caputo", "riemann_liouville")


def test_explicit_integer_time_operator_uses_first_difference_adjoint():
    cfg = DiscoveryConfig(alpha_grid=(0.9, 1.1), beta_grid=(1.,))
    bank = WeakFractionalFeatureBank(_data(), cfg, time_kind="integer")
    bank.precompute(False)
    exact = integer_time_derivative(bank.U, 1, bank.data.dt)
    assert bank.available_alpha_modes() == ("integer",)
    np.testing.assert_allclose(bank.target(1.), bank.weak.weak_inner(exact))


def test_polish_respects_positive_order_gap_and_keeps_identity():
    class Bank:
        beta_grid = np.array([0., 0.2, 0.6, 1.])
        def target_exact(self, alpha, alpha_mode=None):
            return np.array([1., 0.5, 1.5])
        def library_exact(self, alpha, p_tuple, beta_tuple, alpha_mode=None):
            _, b = beta_tuple
            return np.array([[1., 1.], [0., b], [0., 1 + b]])
    cfg = DiscoveryConfig(beta_min_positive=0.7)
    m = _polish_selected_orders_exact(Bank(), _model(), cfg, ridge=0)
    assert m.beta_tuple[0] == 0
    assert m.beta_tuple[1] == pytest.approx(0.7)


def test_exact_refit_handles_rank_deficiency_at_zero_ridge():
    bank = SimpleNamespace(target=lambda alpha: np.arange(6.),
                           library=lambda p, b: np.column_stack((np.arange(6.), np.arange(6.))))
    coef, error = fit_coefficients_for_structure(bank, 1., [(0, 1), (0, 1)], ridge=0)
    np.testing.assert_allclose(coef, [.5, .5])
    assert error < 1e-14


def test_integral_pruning_sets_model_alpha_before_building_library():
    class Bank:
        time_form = "caputo_integral"
        active = 0.6
        def target(self, alpha, alpha_mode=None):
            self.active = alpha
        def library(self, powers, betas):
            return np.diag([1., self.active])
    bank = Bank()
    ratios = term_contribution_ratios(SimpleNamespace(bank=bank), _model())
    np.testing.assert_allclose(ratios, np.ones(2) / np.sqrt(2))


@pytest.mark.parametrize("kind,side", [("spectral_directional", "spectral_directional"),
                                       ("riesz", "riesz_like"), ("caputo", "right")])
def test_json_records_actual_weak_family_and_strictly_parses(tmp_path, kind, side):
    path = tmp_path / "fde.json"
    save_selected_fde(_model(), path, config=DiscoveryConfig(spectral_riesz=True),
                      operator={"space_kind": kind, "space_side": "right", "time_kind": "caputo"})
    def reject_constant(token):
        raise ValueError(token)
    payload = json.loads(path.read_text(), parse_constant=reject_constant)
    assert payload["operator"]["space_kind"] == kind
    assert payload["operator"]["space_side"] == side
    assert {term["side"] for term in payload["terms"]} == {side}
    assert payload["pareto_selected"]["full_data_rel_l2"] is None


def test_json_rejects_missing_coefficients(tmp_path):
    with pytest.raises(ValueError, match="missing coefficient"):
        save_selected_fde({"alpha": 1, "terms": [(0, 2)]}, tmp_path / "fde.json")


def test_second_difference_rejects_short_input():
    with pytest.raises(ValueError, match="at least 3"):
        integer_time_derivative(np.ones((2, 3)), 2, 0.5)
