# Projected temporal target error

From the package root run

```bash
PYTHONPATH=. python reproduce/check_projected_target_error.py
```

The three independent modal solutions use the physical coefficients and orders
of the space-RD, time–space-RD and superunit benchmarks. Each Riesz case uses both controlled three-harmonic initial data and all Fourier modes of the actual benchmark initial conditions for seeds 0 through 4. All time–space reference fields use independent modal propagation rather than the L1 data generator. The superunit solution uses the
benchmark's initial data and zero initial velocity. The first grid is the
publication discretisation and test basis. The second halves the time step
while keeping test counts and physical widths fixed.

Both deterministic and stochastic errors use the same quadrature, row
normalisation and reference norm. The relative noise RMS is obtained exactly
from the variances of the weak rows for independent multiplicative uniform
perturbations (no Monte Carlo approximation). For fractional time the primary
reference sets the initial derivative row to zero, matching the production L1
convention. The last column instead uses the right-hand limit at zero. The subunit propagator for the full benchmark spectrum is evaluated with a positive integral for negative arguments to avoid cancellation. `reference_checks.json` records verification against the closed-form half-order solution and an independent high-order Gauss–Jacobi check of the Volterra equation. For integer time and the superunit benchmark, the native and exact fields agree to the numerical tolerance tested in the script. Each CSV row gives a field, grid and noise level. The noise ratio is empty at zero noise.
