# Reference outputs used by the final manuscript

`branch_aware_campaign/` contains the final regenerated internal tables, figures, additive-Gaussian results, Weak-Pareto Yu-framework-comparison rows, and environment records. Its `main/` directory contains the aggregate publication tables (plus the per-run weak-row sensitivity file); the individual main-campaign discovery records and cache objects are not redistributed. Per-seed records are included for the additive-Gaussian and superunit experiments. `yu_framework_comparison/` contains the adapted neural fractional-discovery framework and Yu spline comparison outputs (the spline retains the archived identifier `yu2025_optimizer_only`).

The normalized-metric and periodic-domain corrections are included in these outputs. No smoke-test result is used as publication evidence. Absolute local paths and machine device identifiers were removed during packaging, without changing numerical values or hashes.

`diagnostics/` contains analytic-operator, nonlinear-bias, and temporal-target diagnostics. `frozen_soil/` contains derived fits; raw external records are not redistributed.


`order_identifiability/` contains the exact weak-design local spatial-order
sensitivity, five-seed fixed-support order profiles at 0%, 2%, 5%, and 10%
noise, numerical self-checks, environment metadata, and the table rows used in
the manuscript. Reproduce it with
`PYTHONPATH=. python reproduce/run_local_order_identifiability.py`.

`revision_independent_noise/` contains the paired Riesz sensitivity analysis at 5% with distinct random streams for initial fields and measurement noise.
