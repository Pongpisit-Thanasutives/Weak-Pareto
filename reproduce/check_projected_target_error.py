"""Separate clean discretisation error and stochastic error in the weak temporal target.

From Supplementary_Code run:
    PYTHONPATH=. python reproduce/check_projected_target_error.py

Use the publication grids/test bases with controlled three-mode fields, then
repeat the Riesz calculation for the benchmark initial conditions (seeds 0--4).
All reference fields use modal propagation independent of the L1 discretisation.
Temporal refinement holds the rows' physical bandwidths and counts fixed.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from reproduce._revision_io import OUTPUT_ROOT, output_directory, write_csv, write_json

import numpy as np
from scipy import integrate, special

from dataset_configs import load_benchmark, with_uniform_order_grids
from fpde_datasets import _mittag_leffler_e_alpha_1
from fractional_weak_form import caputo_l1_adjoint_tests
from weak_pareto_fde_discovery import WeakFractionalFeatureBank, _default_test_counts


CASES = (
    ("space RD", "synthetic_space_fractional_RD", 1.0, 1.65, 0.04, 0.18),
    ("time-space RD", "synthetic_time_space_fractional_RD", 0.82, 1.55, 0.03, 0.12),
    ("superunit", "synthetic_superunit_fractional_diffusion", 1.65, 2.0, 0.0, 0.12),
)


def exact_modes(t, x, alpha, beta, growth, diffusion):
    """The Caputo derivative on t>0 equals the spatial generator on each mode."""
    length = float((x[1] - x[0]) * len(x))
    field = np.zeros((len(t), len(x)))
    derivative = np.zeros_like(field)
    for mode, amplitude, phase in ((1, 1.0, 0.0), (2, 0.35, 0.3), (3, 0.15, -0.2)):
        k = 2 * np.pi * mode / length
        rate = growth - diffusion * abs(k) ** beta
        z = rate * t**alpha
        time = np.exp(z) if alpha == 1.0 else _mittag_leffler_e_alpha_1(alpha, z)
        term = amplitude * time[:, None] * np.sin(k * x + phase)
        field += term
        derivative += rate * term
    return field, derivative


def subunit_relaxation(z, alpha):
    """Completely monotone integral for E_{alpha,1}(-z) at real z>=0."""
    z = np.asarray(z)
    def integrand(y):
        return (np.exp(-(z*y)**(1/alpha)) /
                (y*y + 2*y*np.cos(np.pi*alpha) + 1))
    value, _ = integrate.quad_vec(integrand, 0, np.inf, epsabs=2e-12, epsrel=2e-12)
    return value * np.sin(np.pi*alpha)/(np.pi*alpha)


def amplification(z, alpha):
    if alpha == 1:
        return np.exp(z)
    if alpha > 1:
        return _mittag_leffler_e_alpha_1(alpha, z)
    values = np.empty_like(z)
    negative = z < 0
    if np.any(negative):
        values[negative] = subunit_relaxation(-z[negative], alpha)
    if np.any(~negative):
        values[~negative] = _mittag_leffler_e_alpha_1(alpha, z[~negative])
    return values


def full_field(t, x, initial, alpha, beta, growth, diffusion):
    k = 2*np.pi*np.fft.rfftfreq(len(x), d=x[1]-x[0])
    rate = growth - diffusion*k**beta
    uhat = amplification(t[:, None]**alpha * rate, alpha) * np.fft.rfft(initial)
    return np.fft.irfft(uhat, n=len(x)), np.fft.irfft(uhat*rate, n=len(x))


def reference_check():
    """Check modal propagation against a closed form and the Volterra equation."""
    z = np.array([0.01, 0.1, 0.5, 2.0, 8.0, 16.0])
    half_error = float(np.max(abs(subunit_relaxation(z, 0.5) - special.erfcx(z))))
    if half_error > 1e-10:
        raise AssertionError("subunit reference failed its analytic half-order test")
    errors = {}
    for alpha in (0.82, 1.0, 1.65):
        nodes, weights = special.roots_jacobi(256, alpha-1., 0.)
        # Includes decay at the extremal magnitude of the Riesz Fourier symbols.
        targets = np.array([0.0, -0.04, -0.5, -3.5, -15.0])
        if alpha > 1:
            targets = targets[:4]  # superunit diagnostic has only three modes
        rhs = (targets * (amplification(((nodes[:,None]+1)/2)**alpha * targets,
                                         alpha).T @ weights) /
               (2**alpha * special.gamma(alpha)))
        error = float(np.max(abs(amplification(targets, alpha) - 1 - rhs)))
        if error > 2e-6:
            raise AssertionError(f"Volterra residual {error} for order {alpha}")
        errors[str(alpha)] = error
    return {"half_order_max_abs_error": half_error,
            "modal_volterra_max_abs_error": errors,
            "jacobi_nodes": 256, "source": "continuum Volterra equation",
            "volterra_acceptance_tolerance": 2e-6}


def measure(case, profile="three_mode", seed=0):
    label, name, alpha, beta, growth, diffusion = case
    data, cfg, _ = load_benchmark(name, profile="paper", seed=seed)
    cfg = replace(with_uniform_order_grids(cfg), noise_percent=0)
    counts = (24, 32) if label == "superunit" else _default_test_counts(*data.shape, budget="paper")
    time_width = max(3 * data.dt, 0.070 * (data.t[-1] - data.t[0] + data.dt))
    rows = []
    for refinement in (1, 2):
        t = np.linspace(data.t[0], data.t[-1], refinement * (len(data.t) - 1) + 1)
        if profile == "benchmark_ic":
            u, rhs = full_field(t, data.x, data.U[0], alpha, beta, growth, diffusion)
            np.testing.assert_allclose(u[0], data.U[0], atol=2e-12)
        else:
            u, rhs = exact_modes(t, data.x, alpha, beta, growth, diffusion)
            if label == "superunit" and refinement == 1:
                np.testing.assert_allclose(u, data.U, atol=2e-12)
        if profile == "benchmark_ic" and alpha == 1 and refinement == 1:
            np.testing.assert_allclose(u, data.U, atol=2e-12)
        grid = replace(data, t=t, U=u)
        bank = WeakFractionalFeatureBank(grid, cfg, test_budget="paper", test_counts=counts,
                                         time_width=time_width)
        w = caputo_l1_adjoint_tests(bank.time_tests, t, alpha)
        basis = bank.space_tests
        h = grid.dt * grid.dx
        b_numeric = bank._target_direct(alpha)
        # Fractional Caputo integral at zero and its continuous right limit can differ.
        # Save both reference conventions; use zero at the initial L1 row in the main check.
        b_limit = bank.weak.weak_inner(rhs)
        if alpha != 1.0:
            rhs[0] = 0.0
        b_exact = bank.weak.weak_inner(rhs)
        error = np.linalg.norm(b_numeric - b_exact)
        refnorm = np.linalg.norm(b_exact)
        np.testing.assert_allclose(b_numeric.reshape(len(w), len(basis)),
                                   h * (w @ u @ basis.T), atol=1e-14, rtol=1e-11)
        # Independent multiplicative noise U*(1+rho*Z), Var(Z)=1/3.
        unit_variance = h**2 / 3 * ((w**2) @ (u**2) @ (basis**2).T)
        for noise in (0.0, 0.5, 1.0, 2.0):
            noise_rms = noise / 100 * np.sqrt(np.sum(unit_variance))
            rows.append(dict(
                case=label, profile=profile, ic_seed=(seed if profile == "benchmark_ic" else None),
                alpha=alpha, nt=len(t), nx=len(data.x),
                temporal_refinement=refinement, weak_rows=bank.n_points,
                noise_percent=noise,
                relative_discretisation_error=error/refnorm,
                relative_noise_rms=noise_rms/refnorm,
                error_to_noise=(error/noise_rms if noise_rms > 0 else None),
                relative_discretisation_error_right_limit=(
                    np.linalg.norm(b_numeric-b_limit)/np.linalg.norm(b_limit))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=OUTPUT_ROOT / "projected_target")
    args = parser.parse_args()
    with output_directory(args.out):
        run(args.out)


def run(out):
    rows = [row for case in CASES for row in measure(case)]
    rows.extend(row for case in CASES[:2] for seed in range(5)
                for row in measure(case, profile="benchmark_ic", seed=seed))
    write_json(out / "reference_checks.json", reference_check())
    write_csv(out / "projected_target_error.csv", rows)
    for row in rows:
        if row["noise_percent"] == 2 and row["temporal_refinement"] == 1:
            print(row)


if __name__ == "__main__":
    main()
