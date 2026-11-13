# Manuscript result-to-script guide

Use manuscript LaTeX labels or the descriptions below; table numbers can change during typesetting. [Reproduction commands](../reproduce/README.md) give executable commands and dependencies. Archive paths below are relative to `reproduce/reference_results/`. Current noisy Riesz results use `primary_riesz/` throughout, with the separate two-term example in `primary_two_term_riesz/`.

## Current revision evidence

| Result | Driver in `reproduce/` | Reference files |
|---|---|---|
| Primary short/fourfold Riesz cohort and wrong spatial-family fits | `revision_primary_riesz.py` | `primary_riesz/runs/`, `summary.csv`, `wrong_family/`; source reuse recorded in `reused_reference_provenance.json` |
| Riesz main rows, representative equations and representative forward errors | `revision_primary_diagnostics.py` | `primary_riesz/diagnostics/table_main_riesz.csv`, `table_equations_riesz.csv`, `table_forward_riesz.csv` |
| Riesz local/fitted order sensitivity, full-selector margins and identity alternatives | `revision_primary_diagnostics.py` | `primary_riesz/diagnostics/local_order_summary.csv`, `local_order_profiles.csv`, `fitted_sensitivity.csv`, `full_selector_margin_summary.csv`, `identity_alternatives.json` and supporting files |
| Untouched-field prediction of all twenty primary short-window space-Riesz 5% fits | `revision_prediction.py` | `primary_riesz/predictions/full_riesz_predictions.csv`, `full_riesz_prediction_summary.json`; each row identifies its source fit |
| Separate two-term Riesz challenging example (`tab:appendix`) | `revision_two_term_riesz.py` | `primary_two_term_riesz/runs/`, `table_appendix.csv`; unchanged ADE provenance in `ade_provenance.json` |
| Complete temporal-branch calibration and controlled branch recovery (`tab:branchcontrol`) | `revision_common_field.py` | `revision_branch_calibration/riesz_unrestricted/`, `riesz_linear/`, `control_n0/`, `control_n1/`, `control_n5/`, and combined `summary.csv` |
| Temporal score/noise mechanism | `revision_temporal_profiles.py` | `revision_temporal_profiles/profiles.csv`, `minima.csv`, `metadata.json`, and profile figures |
| Expanded, matched denoising comparison | `revision_smoothing.py` | `revision_smoothing_matched/runs.jsonl`, `aggregate.csv`, `aggregate_wilson95.json`, `inputs/`, `verification.json` |
| Confirmation with twenty new paired noise realizations | `revision_smoothing_confirmation.py` | `revision_smoothing_confirmation/protocol_frozen.json`, `runs.jsonl`, `per_run.csv`, `aggregate.json`, `inputs/`, `verification.json` |
| Raw pointwise follow-up on the same twenty observations | `revision_raw_pointwise_followup.py` | `revision_raw_pointwise_followup/aggregate.json` and per-seed records. Input arrays and the frozen numerical source come from `revision_smoothing_confirmation/`. |
| Fixed NLM preprocessing for Weak-Pareto on the same twenty observations | `revision_weak_nlm_followup.py` | `revision_weak_nlm_followup/protocol_frozen.json`, `runs.jsonl`, `aggregate.json`, `inputs/`, and verification records. Subsequent exploratory comparison; original raw-weak/Gaussian-pointwise confirmation is unchanged. |
| Broader spectral excitation and fixed-temporal-operator diagnostic | `revision_excitation.py`; secondary summaries from `revision_excitation_report.py` | `revision_excitation/runs/`, `fields/`, `summary.csv`, `detail_summary.csv`, `tolerance_rescoring.csv` |
| Fixed-grid best subset, continuous-fit stability and automatic spatial-family comparison | `revision_additional_selectors.py` | `additional_selectors/grid_summary.csv`, `stability_summary.csv`, `family_summary.csv`, per-run JSON files and `verification.json` |
| Projected temporal discretisation error and noise floor | `check_projected_target_error.py` | `projected_target_error/projected_target_error.csv`, `reference_checks.json` |

Branch calibration retains every admitted branch finalist. Its unrestricted comparison can be unavailable when a finalist is nonlinear; the linear solver does not silently discard it. The temporal profiles and fixed-temporal-operator excitation arm use oracle information only for diagnosis. The supplementary family comparison uses a calibration field for selection, whereas the primary Riesz prediction uses an untouched field. These are different experiments.

The primary archive preserves the provenance of reused records. Its [README](../reproduce/reference_results/primary_riesz/README.md) explains why numerical replay checks for some older records do not establish bytewise field identity. See [RESULTS_STATUS.md](../RESULTS_STATUS.md) for a complete distinction between current, retained and historical evidence.

## Main tables and retained original evidence

| LaTeX label | Current source |
|---|---|
| `tab:method-positioning` | Authored manuscript comparison and `Manuscript/references.bib`. |
| `tab:benchmarks`, `tab:searchranges` | `fpde_datasets.py`, `dataset_configs.py`, `scripts/export_canonical_configs.py`. |
| `tab:main` | FADE/Burgers rows from `branch_aware_campaign/main/table_main.csv`; Riesz rows from `primary_riesz/diagnostics/table_main_riesz.csv`. |
| `tab:rdnoise` | `primary_riesz/summary.csv` and its seed-level fits. Original shared-stream Riesz noise tables are historical. |
| `tab:local-identifiability` | Retained clean oracle results in `order_identifiability/`; refreshed noisy Riesz profiles in `primary_riesz/diagnostics/`. |
| `tab:superunit` | `superunit_final/` for the original five-seed diagnostic; `revision_comparators/` experiment `superunit1` for the twenty-seed 1% replication. |
| `tab:robustness` | Original FADE comparison in `branch_aware_campaign/main/`; twenty-seed FADE 20% results in `revision_comparators/`, experiment `fade20`. |
| `tab:ablation` | Original controls and full-polish row in `branch_aware_campaign/main/`; current raw no-polish and Gaussian-smoothed rows in `revision_smoothing_matched/`, with the matched coefficient refit. |
| `tab:progress`, `tab:burgers`, `tab:runtime`, `tab:conditioning`, `tab:ksens` | Retained support-size, Burgers, timing, conditioning and weak-row-count files in `branch_aware_campaign/main/`; corresponding original `make_tables.py`/`make_ksens.py` commands. |
| `tab:elbow-margin-sensitivity` | Current Riesz full selections in `primary_riesz/diagnostics/`; retained non-Riesz controls in `revision_selector/`. Earlier restricted profiles remain explicitly diagnostic. |
| `tab:appendix` | `primary_two_term_riesz/table_appendix.csv`: refreshed two-term Riesz rows and unchanged ADE rows. |
| `tab:forward`, `tab:equations` | Riesz rows from `primary_riesz/diagnostics/table_forward_riesz.csv` and `table_equations_riesz.csv`; unchanged non-Riesz rows from the original main archive. |
| `tab:gaussian-noise` | `branch_aware_campaign/additive_gaussian/`; generated by `scripts/run_alternative_robustness.py`. |
| `tab:frozen-soil` | `real_data/frozen_soil_creep_weak.py` and `frozen_soil/`; [raw-data guide](../external_data/frozen_soil/README.md). |
| `tab:twod`, `tab:twod-width`, `tab:twod-resolution` | Corrected implementation and archives indexed by the [2D guide](../two_dimensional/README.md). |
| `tab:yu` | `yu_framework_comparison/` and `branch_aware_campaign/yu_weak/`. The operators differ, so recovery is agreement with the nominal FADE equation; timings concern the documented CPU and budgets. |

Original table emitters can reproduce historical outputs, including superseded Riesz rows. They do not by themselves regenerate every revised table. `revision_riesz/`, `revision_branches/` and old `revision_comparators/fade10` outputs are not the current sources for the corresponding revised claims.

## Figures

Run the commands from the repository root. The renderers write to `results/figures/`.

| Figure | Renderer and inputs |
|---|---|
| `fig:overview` | `python -m reproduce.make_graphical_overview`. The heatmap uses the clean FADE field obtained with `python scripts/fetch_benchmark_data.py` and the original seeded additive-noise formula. The elbow and FADE fit come from `branch_aware_campaign/main/`, complete-recovery counts for the same twenty observations from `revision_smoothing_confirmation/` and `revision_raw_pointwise_followup/`, and the 2D fit from `two_dimensional/reference_results/per_run_B.jsonl`. |
| Graphical abstract | Original conceptual artwork supplied in the separate manuscript package as `GraphicalAbstract.pdf`. |
| `fig:robustness` | `python -m reproduce.render_archived_paper_figures --only robustness`; retained FADE `table_robustness.csv`, using the unregularised pointwise baseline. |
| `fig:pareto` | Same renderer with `--only pareto`; retained `table_progress.csv`. |
| `fig:burgers` | Same renderer with `--only burgers`; retained `figure_burgers_curve.csv`. |
| Temporal score/noise profiles | `revision_temporal_profiles.py`; current profile CSVs and separate temporal branches. |

## Mathematical checks

| Quantity | Verification source |
|---|---|
| Fixed-test variance and pointwise spectral noise | `reproduce/check_variance_scaling.py` |
| Periodic Riesz and Caputo discretisation | `reproduce/check_operator_convergence.py` |
| Quadratic weak-feature noise bias | `reproduce/check_nonlinear_bias.py` |
| Local spatial-order sensitivity | `reproduce/run_local_order_identifiability.py`; primary noisy refresh above |
| Projected target error/noise | `reproduce/check_projected_target_error.py` |
| Covariance-aware temporal noise profiles | `reproduce/revision_temporal_profiles.py` |
| Branch propagation/calibration, identity diagnostics, supplementary selectors | `tests/test_branch_validation.py`, `tests/test_primary_riesz_protocol.py`, `tests/test_supplementary_selectors.py` |

[TEST_RESULTS.md](../TEST_RESULTS.md) records validation performed on the release; the presence of a script or reference output is not a claim that every historical campaign was rerun.
