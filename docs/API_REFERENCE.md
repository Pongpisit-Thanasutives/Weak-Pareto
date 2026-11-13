# API reference for the paper code

This document explains the main classes/functions used by the proposed method and baselines.


## Dataset helpers in `dataset_configs.py`

Use these functions to load benchmark data and the matching canonical config.

- `benchmark_spec(dataset_name, ...)`: **recommended notebook API**. Returns one dictionary for exactly one dataset name. The dictionary contains `data`, `config`, `truth_spec`, expected structure fields, and a config fingerprint.
- `load_benchmark(dataset_name, ...)`: tuple-oriented wrapper returning `(data, config, truth_spec)`.
- `benchmark_specs(dataset_names=[...], ...)`: plural helper for scripts that intentionally loop over many datasets. Omit `dataset_names` to run all loadable packaged benchmarks.
- `available_benchmark_dataset_names(...)`: returns the dataset names loadable in the current checkout.

Example:

```python
from dataset_configs import benchmark_spec

spec = benchmark_spec(
    "synthetic_space_fractional_RD",
    profile="notebook",
    noise_percent=0.1,
    seed=0,
)
data = spec["data"]
config = spec["config"]
truth = spec["truth_spec"]
```

This replaces the older pattern of calling `benchmark_specs(...)` and filtering a list by hand.

## Independent measurement noise

Historical convenience defaults reuse `config.seed` for the synthetic initial field and measurement noise. They are retained for replay of historical results. For a new experiment, generate observations once from a separate measurement stream, disable further noise injection, and retain the configuration seed for splitting and optimisation. This gives weak and pointwise methods exactly the same measurements:

```python
import dataclasses
import numpy as np
from dataset_configs import load_benchmark, with_uniform_order_grids
from fpde_datasets import add_multiplicative_uniform_noise
from weak_pareto_fde_discovery import run_weak_pareto_discovery
from pareto_fde_discovery import run_pareto_discovery

seed = 3
noise_percent = 10.0
clean, config, truth = load_benchmark(
    "synthetic_two_fractional_rhs", profile="paper",
    noise_percent=noise_percent, seed=seed,
)
config = with_uniform_order_grids(config)
noise_seed = int(np.random.SeedSequence([seed, 20261103]).generate_state(
    1, dtype=np.uint64)[0])
observed = dataclasses.replace(clean, U=add_multiplicative_uniform_noise(
    clean.U, noise_percent, noise_seed))
fitting_config = dataclasses.replace(config, noise_percent=0.0)
weak_result = run_weak_pareto_discovery(
    observed, fitting_config, test_budget="paper", verbose=False)
strong_result = run_pareto_discovery(observed, fitting_config, verbose=False)
```

`noise_percent=10.0` means 10%, not 0.1. Namespace `20261103` reproduces the revision's independent-noise protocol; choose a different declared namespace for a new independent campaign. With real measured data, supply the observed field directly and set `noise_percent=0.0`. Do not first call `load_dataset_by_name` with positive noise and then add noise a second time.

The lower-level `WeakFractionalFeatureBank(..., measurement_seed=...)` accepts a separate measurement seed. The convenience wrappers do not forward that option, and the pointwise bank has no equivalent constructor argument. The once-noised-field route above works across both APIs without altering historical defaults.

## `DiscoveryConfig` in `pareto_fde_discovery.py`

Holds the canonical search space and runtime budget for one discovery run.

Important fields:

- `alpha_grid`: declared temporal-order grid. With `branch_aware_time=True`, it is partitioned into mode-confined banks and never interpolated across `alpha=1`.
- `branch_aware_time`: use separate subunit, exact-integer, and superunit modes (default `True`). The `False` setting requires a single-mode interval.
- `alpha_branch_epsilon`: numerical gap between a fractional branch and the exact integer candidate (default `1e-3`).
- `beta_grid`: spatial derivative orders used for interpolation/search.
- `cmax`: maximum number of RHS terms in the best-subset sweep.
- `p_values`: allowed powers in `u**p D_x^beta u`. The canonical paper config uses `(0,1,2)`; `p=0` gives a linear derivative term, `p=1` gives `u D_x^beta u`, and `p=2` gives `u^2 D_x^beta u`.
- `backend`: derivative backend used by the vanilla library.
- `weak_space_kind`: explicit spatial operator family for the weak library. The bounded ADE configuration uses `riemann_liouville`; periodic Fourier configurations select `riesz` or `spectral_directional`.
- `maxiter`, `popsize`: differential-evolution budget.
- `selection`: Pareto-front model-selection rule.

Every method receives the same dataset-specific `DiscoveryConfig`.

## `PDEModel` in `pareto_fde_discovery.py`

Container for one discovered equation:

```text
D_t^alpha u = sum_j xi_j u**p_j D_x^beta_j u
```

Important methods:

- `canonicalized()`: sorts terms so equivalent equations have stable output order.
- `equation()`: returns a readable equation string.
- `to_dict()`: serializes the model for JSON/CSV tracking.

Metric fields keep distinct meanings:

- `train_rel_mse`: variance-normalised training MSE from model selection;
- `val_rel_mse`: variance-normalised held-out MSE used by the DE objective, Pareto dominance, elbow/sparse-relaxed selection, and stopping;
- `objective`: normally `log10(val_rel_mse)` plus declared search penalties;
- `aic`, `bic`: raw-MSE heuristic information-criterion fields, not conventional fixed-response likelihood comparisons across different temporal orders;
- `full_data_rel_l2`: the final exact-order/full-data relative L2 residual reported as `E_fit`.

Exact-order refitting updates the final coefficients and `full_data_rel_l2` but preserves the selection-stage fields. Direct evaluation removes interpolation error from the final conditional refit; the selected support, temporal mode, and optimisation basin can still depend on the order grid and search trajectory.

## `FractionalFeatureBank` in `pareto_fde_discovery.py`

The vanilla/strong-form candidate library.

- `target(alpha)`: pointwise estimate of `D_t^alpha u`.
- `spatial(beta)`: pointwise estimate of `D_x^beta u`.
- `library(p_tuple, beta_tuple)`: strong-form RHS matrix.

This is used by the `vanilla_pareto` baseline.

## `FractionalOperatorSpec` in `fractional_weak_form.py`

Describes a fractional operator used in a weak-form feature.

Important fields:

- `kind`: `caputo`, `riemann_liouville`, `grunwald_letnikov`, `riesz`, `integer`, or `identity`.
- `order`: fractional/integer derivative order.
- `axis`: `t` or `x`.
- `side`: `left`, `right`, or `symmetric` for one-sided operators.

## `SeparableWeakLibrary2D` in `fractional_weak_form.py`

Low-level tensor-product weak integral assembler. Given time tests `rho_k(t)` and space tests `psi_l(x)`, it builds rows of the form

```text
int int U(t,x) rho_k(t) psi_l(x) dx dt
```

and weak operator features such as

```text
int int U(t,x) rho_k(t) (D_x^beta)^* psi_l(x) dx dt.
```

## `WeakFractionalFeatureBank` in `weak_pareto_fde_discovery.py`

Weak replacement for the vanilla feature bank.

- `target(alpha)`: weak projection of the temporal fractional derivative.
- `spatial_feature(p, beta)`: weak feature for `u**p D_x^beta u`.
- `library(p_tuple, beta_tuple)`: weak RHS matrix for a proposed support.

This is the library used by the proposed method. Its optional `measurement_seed` separates synthetic measurement noise from `config.seed`; see the independent-noise recipe above. `target_exact(alpha, alpha_mode)` and `library_exact(alpha, powers, orders, alpha_mode)` evaluate final weak features without order interpolation.

## Proposed method: `weak_pareto`

Location: `weak_pareto_fde_discovery.py`

The paper's proposed method is:

```text
weak candidate library + best-subset Pareto-DE
```

For scripts, call the one-line wrapper:

```python
summary = run_weak_pareto_discovery(data, config, output_dir=...)
```

The publication default is `time_form="derivative"`, which transfers the
branch-specific discrete Caputo--L1 matrix to the temporal tests by transpose.
For a superunit order, the matrix is `L1(alpha-1) @ D1`; its transpose retains
an endpoint-dominated opposite-sign pair, so the initial-rate dependence is
implicit rather than absent. The optional `time_form="caputo_integral"` is a
separate Volterra residual and is not used by the reported superunit experiment.

For teaching/debugging notebooks, the same method can be split into two explicit stages:

```python
bank = build_weak_candidate_library(data, config, test_budget="paper")
problem = build_best_subset_pareto_problem(bank, config)
summary = run_best_subset_pareto_de(problem, config, data=data, output_dir=...)
```

The split version and wrapper are equivalent.  The output summary contains:

- `support_size_progress`: best equation found for each support size `c`;
- `best_by_c`: machine-readable best `PDEModel` per support size;
- `pareto`: non-dominated support-size candidates;
- `selected`: final selected equation.

When `output_dir` is provided, the proposed method writes `support_size_progress.csv` and `support_size_progress.json` so you can track the progress of the best-subset sweep.

Command-line name:

```text
weak_pareto
```

## Baseline: `run_pareto_discovery(...)`

Location: `pareto_fde_discovery.py`

This is the vanilla-library Pareto baseline:

```text
vanilla candidate library + best-subset Pareto-DE
```

Command-line name:

```text
vanilla_pareto
```

## Baseline: `weak_grid_stridge_baseline(...)`

Location: `baselines.py`

This baseline keeps the weak candidate library but replaces Pareto-DE by alpha-grid search plus STRidge over the fixed beta grid.

Command-line name:

```text
weak_grid_stridge
```

## Baseline/ablation: `weak_fixed_library_stability_baseline(...)`

Location: `baselines.py`

This fixed-library ablation repeats weak Grid-STRidge over weak-test scales/splits and reports the most stable fixed-grid support.

Command-line name:

```text
weak_fixed_stability
```

It is only meaningful for fixed candidate libraries. It is not the proposed continuous-order Pareto-DE method.


## Notebook/script consistency helpers in `scripts/run_all_methods.py`

- `run_single_method(method, data, config, output_dir, ...)`: public dispatcher used by notebooks to run exactly one method through the same backend as the command-line script.
- `selected_model_dict(method, result)`: converts method-specific result objects into the same selected-model dictionary schema used in `method_comparison.csv`.
- `run_all_methods(args)`: batch runner used by `scripts/run_all_methods.py` and by notebook 02 for script-equivalent runs.

Notebook 01 uses these helpers so that manually executed notebook cases and command-line benchmark cases are consistent when the top-level controls match.

## Scripts

- `scripts/run_all_methods.py`: run any subset of methods on any subset of datasets/noise levels.
- `scripts/run_publication_benchmarks.sh`: one-command paper benchmark workflow.
- `scripts/find_noise_tolerance.py`: find the highest tested noise level tolerated by the proposed method.
- `scripts/summarize_publication_results.py`: summarize method-comparison CSVs.
- `scripts/export_canonical_configs.py`: export canonical dataset configurations.


CLI overrides: `scripts/run_all_methods.py` accepts `--cmax` and `--p-values` for ablations. The publication script accepts `FPDE_CMAX=5` and `FPDE_P_VALUES="0 1 2"` as environment overrides. Omit them for the canonical paper config.

### Post-selection inactive-term pruning

The paper candidate library intentionally includes competing nonlinear candidates through `p_values=(0,1,2)` and allows an extra support size through `cmax=4`. In clean or low-noise data, a higher-cardinality model may occasionally lower validation error by a tiny numerical amount while giving the extra term negligible fitted RHS contribution. The reported selected equation therefore applies a non-oracle cleanup step: after Pareto-DE selection, term `j` is removed when its contribution ratio `||xi_j theta_j||_2 / ||Theta xi||_2` is below `selected_contribution_prune_tol` or when its coefficient is numerically zero. The remaining structure is refit by the same optimizer. This is applied equally to `weak_pareto` and `vanilla_pareto`; `support_size_progress.csv` still records the unpruned best equation at each support size.

## Temporal mode metadata

`PDEModel.alpha_mode` is one of `fractional_subunit`, `integer`, or
`fractional_superunit`. It is serialised to JSON and CSV outputs and preserved
during exact-order polishing. A fractional value close to one is not equivalent
to the exact integer mode.

## Superunit Caputo diagnostic

`fpde_datasets.make_superunit_fractional_diffusion(...)` generates a
semi-analytic periodic field satisfying `D_t^1.65 u = 0.12 D_x^2 u` with zero
initial velocity.  The time dependence is evaluated with the Mittag--Leffler
series rather than the L1 scheme used by the discovery evaluator.

The diagnostic is registered as
`synthetic_superunit_fractional_diffusion`.  Its canonical candidate config is
broad, but `reproduce/run_superunit_experiment.py` deliberately fixes one
linear RHS term in order to isolate temporal-branch and continuous-order
recovery.  Use the resulting outputs only as a branch/order diagnostic, not as
an unrestricted support-discovery benchmark.


## Optional temporal-branch calibration

`branch_validation.py` exposes a second-trajectory option; the default single-trajectory selector is unchanged.

- `discover_temporal_branch_candidates(bank, config, verbose=False)` performs the full support sweep, elbow choice, pruning and exact refit separately within every admitted branch. It returns one summary per branch and can require more searches than the default method.
- `CalibrationTrajectory(t, x, observed, initial_field, initial_rate=None)` holds independently observed calibration data and separately prescribed initial data. Supply an initial rate for superunit candidates, including an explicit zero array when that is the assumed condition. The initial rate is not imposed on integer or subunit candidates.
- `select_branch_by_calibration(candidates, calibration, expected_modes=..., space_kind="riesz")` returns the selected candidate index and every positive-time observed-field error. Exactly one finalist from each declared branch is required. No final test field or reference parameter enters this API.
- `predict_periodic_linear(model, t, x, initial_field, initial_rate=None, space_kind="riesz")` supports linear (`p=0`) periodic Riesz and directional Fourier models. It uses analytic integer evolution, negative-axis inversion and a guarded complex Mittag–Leffler evaluator with checked higher-precision fallback.

```python
from branch_validation import (
    CalibrationTrajectory, discover_temporal_branch_candidates,
    select_branch_by_calibration,
)

# bank/config describe the fitting field; calibration arrays are supplied separately.
branch_results = discover_temporal_branch_candidates(bank, config)
candidates = [result["selected"] for result in branch_results]
calibration = CalibrationTrajectory(
    calibration_t, calibration_x, calibration_observed,
    prescribed_initial_field, prescribed_initial_rate,
)
selected_index, errors = select_branch_by_calibration(
    candidates, calibration, expected_modes=bank.available_alpha_modes(),
    space_kind=bank.space_kind,
)
```

If any finalist is nonlinear or cannot be propagated accurately, the comparison raises an explicit exception. Do not silently remove that candidate. In particular, an unrestricted fit is not automatically eligible for the current linear solver. A calibration field used for selection must not be reported as an untouched prediction test. See `reproduce/revision_common_field.py` for separate fitting, calibration and final-test fields.

## Identity ambiguity

`identity_ambiguity.compare_identity_alternative(bank, selected, train_rows, val_rows, ridge, max_low_order=0.5, min_abs_correlation=0.98, max_relative_score_increase=0.05)` examines a two-linear-term Riesz fit whose smaller positive order is at most 0.5. Other support patterns return `None`; an incompatible spatial family raises an error.

It compares the fitted low-order column with an exact-identity replacement. Validation coefficients use only training rows; both exported equations have coefficients refitted on all rows. The default flag requires absolute column correlation at least 0.98 and a validation-score increase no larger than 5%. The result includes both equations, scores, correlation, thresholds and the ambiguity flag. These configurable thresholds are diagnostics, not probabilities. The function does not automatically prefer identity or exclude genuine low positive orders; either change needs an independent physical prior.

## Supplementary selectors

`supplementary_selectors.py` contains three explicitly scoped alternatives, documented in [ADDITIONAL_SELECTORS.md](../ADDITIONAL_SELECTORS.md):

- `ExhaustiveTwoTermGridOptimizer` enumerates distinct one-/two-column grid subsets for derivative-form weak features. It requires a positive ridge and rejects alpha-dependent integral-form RHS features. Spatial nodes obey the same positive-order snapping rule as ordinary evaluation. Penalised enumeration is branchwise; default unpenalised validation then compares branches and power patterns. This is not a continuous global optimum.
- `stability_consensus(models)` chooses the modal powers/branch/identity structure and returns median orders plus vote diagnostics. The reproduction driver freezes one observed field across all width/split fits and performs the final exact coefficient refit. This differs from `weak_fixed_library_stability_baseline`, which uses a fixed dictionary and STRidge.
- `select_family_by_calibration(candidates, calibration, score_tolerance=1e-8)` compares fitted Riesz/directional linear models using the same observed field. It returns the ranking, chosen model and score gap. A gap no larger than the tolerance sets `numerical_tie=True`; the deterministic first-ranked family then does not constitute successful identification. Every candidate must be evaluated; unsupported models raise an error.

These APIs do not change the default selector. Their reference experiments separately report support, complete-operator recovery and conditional parameter errors.
