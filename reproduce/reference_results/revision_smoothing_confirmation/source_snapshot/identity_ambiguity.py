"""Refit and export a measurable identity alternative to a small Riesz order.

The configurable criterion flags ambiguity, not an identifiability probability.
It does not silently delete a potentially genuine fractional operator.
"""
from __future__ import annotations

import numpy as np


def _refit(design, target, rows, ridge):
    x, y = design[rows], target[rows]
    scale = np.linalg.norm(x, axis=0)
    scale[scale < 1e-14] = 1.
    normalized = x / scale
    if ridge == 0:
        return np.linalg.lstsq(normalized, y, rcond=None)[0] / scale
    return np.linalg.solve(normalized.T @ normalized + ridge*np.eye(x.shape[1]),
                           normalized.T @ y) / scale


def _equation(alpha, mode, powers, orders, coefficients):
    lhs = "u_t" if mode == "integer" else f"D_t^{alpha:.8g} u"
    terms = []
    for p, beta, coeff in zip(powers, orders, coefficients):
        operator = "u" if beta == 0 else f"R_x^{beta:.8g} u"
        product = operator if p == 0 else f"u^{p} ({operator})"
        terms.append(f"({coeff:.8g}) {product}")
    return lhs + " = " + " + ".join(terms)


def compare_identity_alternative(bank, selected, train_rows, val_rows, ridge,
                                 *, max_low_order=.5, min_abs_correlation=.98,
                                 max_relative_score_increase=.05):
    """Return both refitted equations and an explicit ambiguity decision.

    Validation uses coefficients fitted on training rows only. Exported equation
    coefficients use all measured rows. A flag requires sufficient absolute
    column correlation and at most the specified relative validation increase.
    An improvement after substitution also satisfies the score criterion.
    """
    if getattr(bank, "space_kind", None) != "riesz":
        raise ValueError("Identity ambiguity comparison requires an explicitly Riesz feature bank")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be finite and nonnegative")
    if not np.isfinite(max_low_order) or max_low_order <= 0:
        raise ValueError("max_low_order must be finite and positive")
    if not 0 <= min_abs_correlation <= 1:
        raise ValueError("min_abs_correlation must lie in [0,1]")
    if not np.isfinite(max_relative_score_increase) or max_relative_score_increase < 0:
        raise ValueError("max_relative_score_increase must be finite and nonnegative")
    powers, orders = list(selected["p_tuple"]), list(selected["beta_tuple"])
    if tuple(powers) != (0, 0):
        return None
    j = int(np.argmin(orders))
    if not 0 < orders[j] <= max_low_order:
        return None
    alpha, mode = selected["alpha"], selected["alpha_mode"]
    y = bank.target_exact(alpha, mode)
    positive = bank.library_exact(alpha, powers, orders, mode)
    alternative_orders = orders.copy()
    alternative_orders[j] = 0.
    identity = bank.library_exact(alpha, powers, alternative_orders, mode)
    validation_scale = np.var(y[val_rows]) + 1e-14
    scores, training_coefficients, full_coefficients = [], [], []
    for design in (positive, identity):
        train_coef = _refit(design, y, train_rows, ridge)
        training_coefficients.append(train_coef.tolist())
        full_coefficients.append(_refit(design, y, np.arange(len(y)), ridge).tolist())
        scores.append(float(np.mean((y[val_rows]-design[val_rows]@train_coef)**2)/validation_scale))
    score, alternate = scores
    correlation = float(abs(np.corrcoef(positive[:,j], identity[:,j])[0,1]))
    difference = (alternate-score)/max(score, np.finfo(float).tiny)
    criterion = dict(max_low_order=float(max_low_order), min_abs_correlation=float(min_abs_correlation),
                     max_relative_score_increase=float(max_relative_score_increase))
    common = dict(alpha=float(alpha), alpha_mode=mode, spatial_family="riesz", p_tuple=powers)
    positive_model = dict(**common, beta_tuple=orders, coefficients=full_coefficients[0])
    identity_model = dict(**common, beta_tuple=alternative_orders, coefficients=full_coefficients[1])
    for model in (positive_model, identity_model):
        model["equation"] = _equation(alpha, mode, powers, model["beta_tuple"], model["coefficients"])
    return dict(positive_order=float(orders[j]), replaced_term_index=j,
                abs_correlation=correlation, selected_exact_score=score,
                identity_substitution_score=alternate, relative_score_change=float(difference),
                ambiguous=bool(np.isfinite(correlation) and correlation >= min_abs_correlation
                               and difference <= max_relative_score_increase),
                criterion=criterion, positive_refit=positive_model,
                identity_refit=identity_model, training_coefficients=training_coefficients,
                advice="Report both equations when flagged. Prefer identity or impose a positive-order "
                       "bound only when independent physical knowledge justifies that prior; otherwise "
                       "seek a new initial condition with broader spectral excitation.")
