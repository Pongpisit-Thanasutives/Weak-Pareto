"""Optional, externally calibrated selection among complete temporal-branch fits.

This module is deliberately separate from the one-trajectory default.  Fit one
complete Pareto-selected model in every admitted Caputo branch; compare their
predicted *fields* on a supplied second trajectory.  The calibration trajectory
is then used for model selection and must not be called a final test set.
Only declared periodic linear spatial families have a forward solver here.
No coefficients, orders, or support labels from a reference equation are used.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import gammaln

from pareto_fde_discovery import ParetoFDEOptimizer
from temporal_modes import model_mode
from weak_pareto_fde_discovery import (
    build_best_subset_pareto_problem, run_best_subset_pareto_de,
)

SUPPORTED_FAMILIES = ("riesz", "spectral_directional")


class UnsupportedPredictionError(ValueError):
    """A candidate cannot be compared by the declared forward solver."""


class PredictionAccuracyError(RuntimeError):
    """The propagator could not meet its numerical accuracy guard."""


@dataclass(frozen=True)
class CalibrationTrajectory:
    """Independent observations with explicitly supplied initial data.

    ``initial_rate`` is required if any candidate has alpha > 1; an assumed
    zero rate must be supplied explicitly.  Observations at t=0 are excluded
    from scoring. ``x`` samples one period without a duplicated endpoint.
    """

    t: np.ndarray
    x: np.ndarray
    observed: np.ndarray
    initial_field: np.ndarray
    initial_rate: np.ndarray | None = None


def _decay_e1(alpha: float, decay: float, t: np.ndarray) -> np.ndarray:
    """Real negative-axis E_(alpha,1), via Laplace inversion.

    This integral is independent of the Caputo L1 discretisation used to fit.
    Splitting at zero resolves the narrow kernel for alpha close to one.
    """
    if alpha == 1.0:
        return np.exp(-decay * t)
    if decay == 0.0:
        return np.ones_like(t)
    angle = np.pi * alpha
    log_scale = np.log(decay) / alpha
    # u=alpha*log(r/scale). Tails are exponentially small uniformly in alpha.
    def integrand(u):
        kernel = np.sin(angle) / (2.0 * np.pi * alpha * (np.cosh(u) + np.cos(angle)))
        exponent = np.full(t.shape, -np.inf)
        positive = t > 0
        exponent[positive] = log_scale + u / alpha + np.log(t[positive])
        return kernel * np.exp(-np.exp(np.clip(exponent, -745., 709.)))
    value = sum(quad_vec(integrand, a, b, epsabs=2e-12, epsrel=2e-12)[0]
                for a, b in ((-55.0, 0.0), (0.0, 55.0)))
    if alpha > 1.0:
        scale = np.exp(log_scale)
        value += (2.0 / alpha * np.exp(scale * t * np.cos(np.pi / alpha))
                  * np.cos(scale * t * np.sin(np.pi / alpha)))
    if np.any(t == 0.0):
        if np.max(np.abs(value[t == 0.0] - 1.0)) > 2e-7:
            raise PredictionAccuracyError("negative-axis quadrature failed its initial-value check")
        value[t == 0.0] = 1.0
    return value


def _series_float(alpha: float, beta: float, z: np.ndarray) -> np.ndarray:
    """Guarded complex Mittag--Leffler series for modest arguments.

    Positive-real series has no cancellation. Complex or negative arguments
    are rejected when cancellation destroys eight or more digits. A numerical
    failure must abort a comparison, never silently discard a candidate.
    """
    z = np.asarray(z, dtype=complex)
    total = np.full(z.shape, np.exp(-gammaln(beta)), dtype=complex)
    absolute = np.abs(total)
    logz = np.zeros_like(z)
    nz = z != 0.0
    logz[nz] = np.log(z[nz])
    for k in range(1, 1500):
        term = np.zeros_like(z)
        with np.errstate(over="ignore", invalid="ignore"):
            term[nz] = np.exp(k * logz[nz] - gammaln(alpha * k + beta))
        total += term
        absolute += np.abs(term)
        if not np.all(np.isfinite(total)) or np.max(absolute) > 1e250:
            raise PredictionAccuracyError("Mittag--Leffler propagation overflowed")
        if np.max(np.abs(term)) <= 2e-15 * max(1.0, float(np.max(np.abs(total)))):
            if np.any(absolute > 1e8 * np.maximum(1.0, np.abs(total))):
                raise PredictionAccuracyError("Mittag--Leffler series lost accuracy to cancellation")
            return total
    raise PredictionAccuracyError("Mittag--Leffler series did not converge")


def _series_high_precision(alpha: float, beta: float, z: np.ndarray) -> np.ndarray:
    """Evaluate a difficult complex series twice with independent precision.

    The peak-term scale determines a conservative digit budget. We require
    agreement after adding 40 digits; this is a numerical acceptance guard,
    not a claim of a rigorous interval enclosure. Each context is local, so
    simultaneous calls do not mutate mpmath's global precision.
    """
    from mpmath import mp
    values = np.asarray(z, dtype=complex)
    radius = float(np.max(np.abs(values)))
    with np.errstate(over="ignore", invalid="ignore"):
        peak_digits = np.power(radius, 1.0 / alpha) / np.log(10.0)
    if not np.isfinite(peak_digits) or peak_digits > 350:
        raise PredictionAccuracyError("complex propagator exceeds the validated precision budget")
    digits = max(60, int(np.ceil(peak_digits)) + 35)

    def evaluate(precision):
        ctx = mp.clone()
        ctx.dps = precision
        aa, bb = ctx.mpf(alpha), ctx.mpf(beta)
        tolerance = ctx.power(10, -(precision - 15))
        gamma_ratios = []
        previous_gamma = ctx.gamma(bb)
        # Reuse gamma ratios across all time points at this rate/order.
        def ratio(k):
            nonlocal previous_gamma
            while len(gamma_ratios) < k:
                current = ctx.gamma(aa * (len(gamma_ratios) + 1) + bb)
                gamma_ratios.append(previous_gamma / current)
                previous_gamma = current
            return gamma_ratios[k - 1]
        result = []
        for value in values.ravel():
            zz = ctx.mpc(float(value.real), float(value.imag))
            term = total = 1 / ctx.gamma(bb)
            for k in range(1, 4097):
                term = term * zz * ratio(k)
                total += term
                if abs(term) <= tolerance * max(1, abs(total)):
                    result.append(complex(total))
                    break
            else:
                raise PredictionAccuracyError("high-precision Mittag--Leffler series did not converge")
        return np.asarray(result).reshape(values.shape)

    low, high = evaluate(digits), evaluate(digits + 40)
    if (not np.isfinite(high).all() or
            np.any(np.abs(low - high) > 2e-11 * np.maximum(1.0, np.abs(high)))):
        raise PredictionAccuracyError("high-precision propagator failed precision agreement")
    return high


def _series(alpha: float, beta: float, z: np.ndarray) -> np.ndarray:
    """Use the fast series when safe and guarded high precision otherwise."""
    try:
        return _series_float(alpha, beta, z)
    except PredictionAccuracyError:
        return _series_high_precision(alpha, beta, z)


def _propagate(alpha, rate, t, initial, velocity):
    if abs(rate.imag) <= 1e-13 * max(1.0, abs(rate.real)) and rate.real <= 0.0:
        e1 = _decay_e1(alpha, -rate.real, t)
        result = initial * e1
        if velocity != 0.0:
            # d/dt [t E_(alpha,2)(lambda t^alpha)] = E_(alpha,1)(lambda t^alpha).
            integral = quad_vec(lambda s: _decay_e1(alpha, -rate.real, s * t) * t,
                                0.0, 1.0, epsabs=1e-10, epsrel=1e-10)[0]
            result = result + velocity * integral
        return result
    if alpha == 1.0:
        return initial * np.exp(rate * t)
    z = rate * t ** alpha
    result = initial * _series(alpha, 1.0, z)
    if velocity != 0.0:
        result += velocity * t * _series(alpha, 2.0, z)
    return result


def predict_periodic_linear(model: Mapping[str, Any], t, x, initial_field, *,
                            initial_rate=None, space_kind="riesz") -> np.ndarray:
    """Predict a declared periodic linear equation from supplied initial data.

    Supports Riesz ``-|k|^beta`` and directional ``(ik)^beta`` symbols, with
    beta=0 represented by the identity. Nonlinear terms, bounded-domain
    operators, missing superunit initial rates, or unsafe numerical propagation
    raise explicit exceptions. No fitted candidates are silently omitted.
    """
    if space_kind not in SUPPORTED_FAMILIES:
        raise UnsupportedPredictionError(f"unsupported periodic spatial family {space_kind!r}")
    if any(not np.isfinite(float(p)) or float(p) != 0.0 for p in model["p_tuple"]):
        raise UnsupportedPredictionError("common-field solver supports p=0 linear terms only")
    alpha = float(model["alpha"])
    if not 0.0 < alpha < 2.0:
        raise ValueError("alpha must be in (0,2)")
    mode = model_mode(alpha, model.get("alpha_mode"))
    if mode == "integer":
        alpha = 1.0
    t, x = np.asarray(t, float), np.asarray(x, float)
    initial = np.asarray(initial_field, float)
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or t[0] != 0 or np.any(np.diff(t) <= 0):
        raise ValueError("t must start at zero and be strictly increasing")
    if x.ndim != 1 or len(x) < 4 or not np.isfinite(x).all() or not np.allclose(np.diff(x), x[1] - x[0], rtol=1e-10, atol=1e-12) or x[1] <= x[0]:
        raise ValueError("x must be a uniformly spaced increasing periodic grid")
    if initial.shape != x.shape or not np.isfinite(initial).all():
        raise ValueError("initial_field must contain one finite value per spatial node")
    if mode == "fractional_superunit" and initial_rate is None:
        raise ValueError("superunit prediction requires an explicit initial_rate")
    velocity = np.zeros_like(initial) if initial_rate is None else np.asarray(initial_rate, float)
    if velocity.shape != initial.shape or not np.isfinite(velocity).all():
        raise ValueError("initial_rate must have the shape of initial_field and be finite")
    if mode != "fractional_superunit" and np.any(velocity != 0):
        raise ValueError("an initial rate is admissible only for alpha > 1")
    betas = np.asarray(model["beta_tuple"], float)
    coefficients = np.asarray(model["coefficients"], float)
    if betas.shape != coefficients.shape or len(betas) != len(model["p_tuple"]) or not np.isfinite(betas).all() or not np.isfinite(coefficients).all() or np.any(betas < 0):
        raise ValueError("finite nonnegative orders and matching coefficient arrays are required")
    k = 2 * np.pi * np.fft.fftfreq(len(x), d=x[1] - x[0])
    rates = np.zeros_like(k, dtype=complex)
    for beta, coefficient in zip(betas, coefficients):
        symbol = np.ones_like(k) if beta == 0.0 else (-np.abs(k) ** beta if space_kind == "riesz" else (1j * k) ** beta)
        if space_kind == "spectral_directional" and len(x) % 2 == 0:
            symbol[len(x) // 2] = np.real(symbol[len(x) // 2])
        rates += coefficient * symbol
    uhat, vhat = np.fft.fft(initial), np.fft.fft(velocity)
    out = np.zeros((len(t), len(x)), dtype=complex)
    # Roundoff-only Fourier modes cannot carry physical information. Explicitly
    # bound their discarded initial amplitude; the threshold is recorded here.
    threshold = 1e-13 * max(1.0, np.linalg.norm(uhat), np.linalg.norm(vhat))
    for j, rate in enumerate(rates):
        if abs(uhat[j]) + abs(vhat[j]) > threshold:
            out[:, j] = _propagate(alpha, rate, t, uhat[j], vhat[j])
    field = np.fft.ifft(out, axis=1)
    if not np.isfinite(field).all() or np.max(np.abs(field.imag)) > 1e-8 * max(1.0, float(np.max(np.abs(field.real)))):
        raise PredictionAccuracyError("periodic prediction is nonfinite or not real")
    field = field.real
    field[0] = initial
    return field


def field_relative_error(prediction, reference):
    prediction, reference = np.asarray(prediction), np.asarray(reference)
    if prediction.shape != reference.shape or prediction.ndim != 2 or not np.isfinite(reference).all() or not np.isfinite(prediction).all():
        raise ValueError("prediction and reference must have matching finite field shapes")
    denominator = float(np.linalg.norm(reference[1:]))
    if denominator == 0.0 or not np.isfinite(denominator):
        raise ValueError("positive-time calibration observations have zero norm")
    error = float(np.linalg.norm(prediction[1:] - reference[1:]) / denominator)
    if not np.isfinite(error):
        raise PredictionAccuracyError("field-error evaluation overflowed")
    return error


def select_branch_by_calibration(candidates: Sequence[Mapping[str, Any]], calibration: CalibrationTrajectory,
                                *, expected_modes: Sequence[str], space_kind="riesz"):
    """Rank ALL supplied branch finalists on one independent observed field.

    The returned index and scores use only candidates and calibration data.
    A final test trajectory is intentionally absent from this API. If any
    candidate cannot be propagated, fail the entire comparison explicitly.
    """
    if len(set(expected_modes)) != len(expected_modes):
        raise ValueError("expected_modes must contain distinct temporal branches")
    if not candidates:
        raise ValueError("at least one fully fitted branch candidate is required")
    modes = [model_mode(float(m["alpha"]), m.get("alpha_mode")) for m in candidates]
    if len(set(modes)) != len(modes) or set(modes) != set(expected_modes):
        raise ValueError("supply exactly one finalist from every admitted temporal branch")
    observed = np.asarray(calibration.observed, float)
    if observed.shape != (len(calibration.t), len(calibration.x)):
        raise ValueError("calibration field must have shape (len(t),len(x))")
    errors = []
    for model in candidates:
        prediction = predict_periodic_linear(model, calibration.t, calibration.x, calibration.initial_field,
                                             initial_rate=(calibration.initial_rate if model_mode(float(model["alpha"]), model.get("alpha_mode")) == "fractional_superunit" else None),
                                             space_kind=space_kind)
        errors.append(field_relative_error(prediction, observed))
    # Deterministic tie break uses the order in expected_modes, not alpha's size.
    winner = min(range(len(candidates)), key=lambda i: (errors[i], list(expected_modes).index(modes[i])))
    return winner, errors


def discover_temporal_branch_candidates(bank, config, *, verbose=False):
    """Run a full support sweep, elbow, pruning and refit within EACH branch.

    Uses the same weak rows, validation split, grid and per-branch DE seed offset
    as the standard optimizer. The sweep and early-stop decision are separate
    within each branch; this can require more searches than the default method.
    Existing one-trajectory defaults and archived selections are unchanged.
    """
    class RestrictedOptimizer(ParetoFDEOptimizer):
        def optimize_fixed_pattern(self, p_tuple, *, seed):
            return self._optimize_fixed_pattern_mode(p_tuple, seed=int(seed) + self.offset,
                                                     alpha_mode=self.mode).canonicalized()
    summaries = []
    for index, mode in enumerate(bank.available_alpha_modes()):
        problem = build_best_subset_pareto_problem(bank, config)
        problem.optimizer = RestrictedOptimizer(bank, problem.train_idx, problem.val_idx, config)
        problem.optimizer.mode, problem.optimizer.offset = mode, 1009 * index
        summary = run_best_subset_pareto_de(problem, config, verbose=verbose, export_selected_fde=False)
        summary["selection_scope"] = "complete within-branch support/order search"
        summaries.append(summary)
    return summaries
