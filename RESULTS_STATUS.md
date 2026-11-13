# Numerical evidence for the revision

The current Riesz results use the independent-measurement-noise protocol below. Original results retained for other benchmarks and historical outputs are listed separately. Reference archives are immutable; [reproduction commands](reproduce/README.md) write to fresh output directories. [The result-to-script guide](docs/PAPER_RESULTS_GUIDE.md) maps manuscript claims to files.

## Current revision evidence

Paths in this table are under `reproduce/reference_results/`.

| Archive | Current use |
|---|---|
| [`primary_riesz/`](reproduce/reference_results/primary_riesz/) | Primary 220-fit Riesz cohort at both horizons; 15 wrong-family fits; refreshed main rows, representative equations, profiles, margins, identity alternatives and untouched-field predictions. Initial-field and measurement-noise streams are independent. Reused records and numerical replay limits are documented in its README. |
| [`primary_two_term_riesz/`](reproduce/reference_results/primary_two_term_riesz/) | Ten independent-noise fits for the separate two-term Riesz example, with unchanged ADE rows and recorded provenance. |
| [`revision_branch_calibration/`](reproduce/reference_results/revision_branch_calibration/) | 220 fits with a complete finalist from each temporal branch: unrestricted and linear Riesz comparisons, and one-term controls at 0%, 1% and 5% noise. Calibration and final prediction use separate fields. Unsupported nonlinear finalists are retained and mark the linear calibration comparison unavailable. |
| [`revision_temporal_profiles/`](reproduce/reference_results/revision_temporal_profiles/) | Exact-feature, true-support temporal profiles and covariance-aware noise diagnostics. These are oracle explanations, not a selection rule. |
| [`revision_smoothing_matched/`](reproduce/reference_results/revision_smoothing_matched/) | Seventy paired FADE fits: Gaussian widths 0, 1, 2, 3, 4, 6 and NLM, five observed fields, two methods, matched exact full-row coefficient refits. |
| [`revision_smoothing_confirmation/`](reproduce/reference_results/revision_smoothing_confirmation/) | Forty fits on twenty new paired FADE noise realizations (seeds 100–119): raw weak versus pointwise at Gaussian width 4, frozen before the new fits. Separate from the earlier five-seed sweep; paired coefficient-error interval conditional on joint support recovery. |
| [`revision_raw_pointwise_followup/`](reproduce/reference_results/revision_raw_pointwise_followup/) | Separate follow-up control on the same twenty archived FADE observations, using the pointwise search and exact refit with the raw field. |
| [`revision_weak_nlm_followup/`](reproduce/reference_results/revision_weak_nlm_followup/) | Twenty additional weak fits on the same archived observations, using the earlier fixed NLM configuration and original weak search settings. This is a subsequent exploratory comparison; no denoiser or bandwidth is selected on these observations and the original confirmation remains unchanged. |
| [`revision_excitation/`](reproduce/reference_results/revision_excitation/) | Eight-mode excitation control: 160 noisy and four clean fits. Unrestricted results are distinct from the diagnostic that supplies the true temporal operator. |
| [`additional_selectors/`](reproduce/reference_results/additional_selectors/) | Matched two-term fixed-grid comparison; sixty continuous width/split fits on frozen observations; eighty spatial-family fits selected on an independent observed calibration field. [Protocol and APIs](ADDITIONAL_SELECTORS.md). |
| [`projected_target_error/`](reproduce/reference_results/projected_target_error/) | Projected temporal discretisation error and measurement-noise perturbation on the implemented weak rows. |

Recovery counts use the independent seed as the replication unit. Errors conditioned on correct support are labelled accordingly. `val_rel_mse` is a selection-stage score; `full_data_rel_l2` is the final exact full-row residual. Calibration observations used to select a model are not an untouched prediction test.

## Retained original evidence

| Archive or component | Current use |
|---|---|
| `branch_aware_campaign/main/`, excluding superseded Riesz rows | Original FADE, Burgers and ADE results; unregularised pointwise comparisons, ablation, support-size progress, conditioning, weak-row sensitivity and timings. |
| `branch_aware_campaign/additive_gaussian/` and figure inputs | Original additive-noise comparisons. Figure 1 uses an additive-noise field for illustration and reports complete FADE recovery for two methods on the same twenty observations with multiplicative noise. |
| `revision_comparators/`: `fade20` and `superunit1` only | Twenty-seed FADE 20% and fixed-support superunit 1% replications. Its `fade10` smoothing rows are superseded. |
| `superunit_final/` | Original five-seed fixed-support superunit diagnostic. |
| `order_identifiability/`, `revision_selector/`, related sensitivity archives | Clean oracle diagnostics and retained non-Riesz controls. Current noisy Riesz profiles and margin results come from `primary_riesz/diagnostics/`. |
| `diagnostics/`, `frozen_soil/` | Mathematical checks and derived Kelvin fits. |
| `branch_aware_campaign/yu_weak/`, `yu_framework_comparison/` | Adapted Yu comparison; timings apply to its recorded CPU and budgets. |

The [2D guide](two_dimensional/README.md) identifies corrected branch-aware outputs and their historical predecessors; it is the authoritative index for that separate implementation.

## Historical and superseded records

`revision_riesz/` and the original stochastic-Riesz rows in `branch_aware_campaign/` used the shared initial-field/noise seed. They are preserved for comparison, not used as the current primary noisy Riesz evidence. `revision_independent_noise/` is the earlier 80-fit independent 5% control; its verified records are explicitly incorporated into `primary_riesz/`, not counted as extra independent replicates. `revision_branches/` is the earlier branch/prediction experiment, superseded by complete branchwise calibration and primary-cohort prediction. The old `revision_comparators/fade10` and any preliminary smoothing outputs are superseded by `revision_smoothing_matched/`.

The original reproduction commands can regenerate historical protocols. `--fast` and `--smoke` outputs are execution checks, not publication evidence.
