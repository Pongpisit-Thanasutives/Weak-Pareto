# Broader-excitation Riesz control

The only intervention in the clean-data generator is the deterministic initial spectrum. For each run seed, replace the original three-mode base by

\[
\widetilde u_0(x)=\sum_{m=1}^{8}m^{-1/2}
\sin\{2\pi m x/L+0.4(m-1)\}+\eta_s(x),
\]

where the perturbation \(\eta_s\) is exactly the smoothed random perturbation used by the original initial condition. Apply a scalar rescaling and mean shift so that the new initial field has the same mean and centered Euclidean norm as the original field for that seed. Modes, amplitudes and phases were fixed before fitting. No recovery outcome was used to choose them.

Retain the original equations, grid, observation horizon, temporal generator, Gaussian weak-test widths and counts, ridge parameter, RHS powers, support-size search, order bounds, DE settings and final selection rule. The space-fractional problem uses the exact Fourier exponential. The time-space problem uses its original modal Caputo L1 recurrence. Its comparison therefore retains the shared-discretization limitation of the original benchmark; an independent positive Laplace-density evaluation of the Mittag–Leffler mode solution quantifies this discrepancy. Doubling the quadrature order and widening the log-rate interval checks reference convergence without an alternating series on large negative arguments.

At 5% and 10% noise, use seeds 0–19 with an independent measurement stream `SeedSequence([seed, 20261103])`. Save one clean, original and independent-reference field per seed, and both noisy fields. The unrestricted fit is the discovery result. The paired `oracle_time` fit supplies the true temporal order **and** branch (1 for space, 0.82 for time-space), but still searches RHS powers, derivative orders and support size. This is a diagnostic, not an automatic correction to discovery. Both fits share identical observed data, tests, train/validation split and search seed. Four additional seed-zero fits at zero noise test recovery in the absence of observational noise.

The clean support-conditioned sensitivity is
\[
S_\beta=\frac{\|(I-P_\Theta)\partial_\beta\theta_\beta\|_2}
{\|\theta_\beta\|_2},
\]
using the true temporal order, exact true-support weak columns and a centered order difference of size \(10^{-4}\). Report the same quantity for the original field, along with the relative endpoint field change and independent-solver discrepancy. This sensitivity is a local diagnostic at known truth, not a pre-discovery guarantee.

Interpret the unrestricted and oracle results jointly. Improvement in the oracle fit can separate spatial-order information from joint temporal-order estimation. Persistent oracle failure can also arise from noisy support selection, low-positive-order substitution for identity, or coefficient/order tradeoffs; it does not prove that the Riesz operator intrinsically lacks identifiable orders. The unmodified selection rule may still be inadequate under some noise conditions even when excitation increases.
