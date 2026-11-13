# Reproducing the manuscript

Run from the repository root after installing `requirements.txt` and fetching the ADE/FADE inputs with `python scripts/fetch_benchmark_data.py`. The [result guide](../docs/PAPER_RESULTS_GUIDE.md) maps claims to archives; [RESULTS_STATUS.md](../RESULTS_STATUS.md) distinguishes current and historical evidence. Commands below write outside the immutable `reproduce/reference_results/` archive. Use a fresh destination after changing a protocol or numerical environment.

The current revision fits used Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0. To match that stack, install the requirements with `numpy==2.3.5` and `scipy==1.17.0` under Python 3.12.14. Individual archives record their other dependencies and any earlier source environments.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.
```

## Primary independent-noise Riesz results

These commands generate the current cohort, wrong-family comparisons, derived diagnostics and untouched-field predictions:

```bash
python reproduce/revision_primary_riesz.py --workers 1 --out results/revised/primary_riesz
python reproduce/revision_primary_diagnostics.py --workers 1 --fits results/revised/primary_riesz/runs --out results/revised/primary_riesz/diagnostics
python reproduce/revision_prediction.py --fits results/revised/primary_riesz/runs --outdir results/revised/primary_riesz/predictions
python reproduce/revision_two_term_riesz.py --workers 1 --out results/revised/primary_two_term_riesz
```

The primary cohort contains 220 fits: per system, five clean seeds at each horizon, twenty short-window seeds at 2%, 5% and 10% noise, and twenty long-window seeds at 5% and 10%. The wrong-family stage adds fifteen long-window space-Riesz fits. The separate two-term Riesz example has ten fits, with unchanged ADE rows retained by provenance.

| System | Short/long horizons | Field grids (time × space) | Test centres (time × space) |
|---|---|---|---|
| Space-Riesz | 1 / 4 | 90 × 96 / 357 × 96 | 30 × 48 / 165 × 48 |
| Time–space Riesz | 3 / 12 | 80 × 80 / 317 × 80 | 26 × 40 / 142 × 40 |

Each long field retains the short prefix at the same time step; paired noise prefixes and physical test widths are fixed. Measurement seeds use `SeedSequence([seed, 20261103])`, separately from initial-field, split and search seeds. For new public-API experiments, use the [once-noised-field recipe](../docs/API_REFERENCE.md#independent-measurement-noise).

The first command recomputes by default. `--reuse-reference` explicitly reuses the verified clean and earlier independent 5% records, preserving their provenance. Some reused records have different reconstructed field byte hashes despite compatible exact residuals; the [primary archive README](reference_results/primary_riesz/README.md) states the numerical replay check and its limits. For prediction directly from such archived fits, use `--fits reproduce/reference_results/primary_riesz/runs` and explicitly add `--allow-platform-roundoff`. This is a numerical replay option, not a claim of bytewise equality. `--legacy-shared-noise` is only for historical prediction.

## Temporal branches and noise diagnostics

Each fit below retains a complete support/order finalist from every admitted branch. Calibration uses a second observed trajectory; a third field is reserved for prediction. The declared linear solver does not rank an unrestricted case when any finalist is nonlinear.

```bash
python reproduce/revision_common_field.py --out results/revised/branch_calibration/riesz_unrestricted
python reproduce/revision_common_field.py --linear-only --out results/revised/branch_calibration/riesz_linear
python reproduce/revision_common_field.py --controls --noise 0 --out results/revised/branch_calibration/control_n0
python reproduce/revision_common_field.py --controls --noise 1 --out results/revised/branch_calibration/control_n1
python reproduce/revision_common_field.py --controls --noise 5 --out results/revised/branch_calibration/control_n5
python reproduce/revision_temporal_profiles.py --out results/revised/temporal_profiles
```

The five calibration commands produce 220 fits and 660 branch finalists, archived in `revision_branch_calibration/`. The temporal profiles use true support and exact features to examine numerator, centred denominator and covariance-aware noise terms. They are explanatory oracle diagnostics, archived separately in `revision_temporal_profiles/`.

## Matched preprocessing, excitation and additional selectors

```bash
python -m pip install -r requirements-denoising.txt
python reproduce/revision_smoothing.py --out results/revised/smoothing_matched
python reproduce/revision_smoothing_confirmation.py --out results/revised/smoothing_confirmation
python reproduce/revision_excitation.py --workers 1 --out results/revised/excitation
python reproduce/revision_additional_selectors.py --stage all --out results/revised/additional_selectors
```

For the archived FADE comparisons, run `python scripts/restore_fade_inputs.py` after fetching the benchmark fields and installing the recorded numerical versions. It reconstructs the 75 input files needed by the archive verifiers and follow-up scripts. Their expected hashes are in [FADE_INPUT_SHA256SUMS.txt](FADE_INPUT_SHA256SUMS.txt).

The smoothing sweep has seventy fits: two methods, five fixed FADE observations, Gaussian widths 0, 1, 2, 3, 4, 6 and NLM. Both methods receive the same processed field and exact full-row coefficient refit. NLM is required; missing dependencies do not trigger substitution with another filter. The reference is `revision_smoothing_matched/`.

The separate [confirmation](SMOOTHING_CONFIRMATION.md) freezes Gaussian width 4 and the original weak windows before twenty new paired noise realizations (seeds 100–119). Its forty fits compare raw weak with smoothed pointwise identification. Its primary paired coefficient-error interval is conditional on both methods recovering support; all failures remain in recovery counts. The reference is `revision_smoothing_confirmation/`.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python reproduce/revision_raw_pointwise_followup.py` for the raw pointwise control on the same twenty observations, using the NumPy and SciPy versions recorded in the confirmation manifest. Its results are in `revision_raw_pointwise_followup/`. The earlier confirmation archive contains the frozen two-method protocol and its paired coefficient-error analysis.

The focused [NLM--Weak follow-up](WEAK_NLM_FOLLOWUP.md) applies the original fixed non-local-means setting to those same twenty observations. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python reproduce/revision_weak_nlm_followup.py --prepare-only`, then the same command without `--prepare-only` (optionally with `--workers 4`). It reuses the original numerical source and configurations, requires scikit-image 0.25.2, and never tunes on the twenty observations. Results are in `revision_weak_nlm_followup/`; comparisons with the archived raw-weak and Gaussian-pointwise fits are subsequent exploratory analyses and do not replace the original prespecified confirmation.

The excitation study has 160 noisy and four clean fits on a prespecified eight-mode initial spectrum. Unrestricted discovery is reported separately from the diagnostic that supplies the true temporal operator. Its reference is `revision_excitation/`; the author-facing secondary summaries can be regenerated with `python reproduce/revision_excitation_report.py --input reproduce/reference_results/revision_excitation --out results/revised/excitation_report`.

The additional-selector command uses five seeds for the matched two-term grid comparison and frozen-field continuous stability controls, and twenty for observed-field spatial-family selection. See [ADDITIONAL_SELECTORS.md](../ADDITIONAL_SELECTORS.md) for the precise search caps, consensus rule, calibration assumptions and numerical-tie handling.

## Retained experiments and historical protocols

The following commands remain useful, but original stochastic-Riesz and old `fade10` smoothing outputs do not replace the current evidence above.

| Purpose | Command |
|---|---|
| Retained twenty-seed FADE 20% and superunit 1% comparisons | `python reproduce/revision_comparators.py --jobs 1 --outdir results/retained_comparators` (also regenerates superseded `fade10` arms) |
| Non-Riesz elbow-margin controls | `python reproduce/revision_selector.py --outdir results/retained_selector` (its historical Riesz rows are superseded by primary diagnostics) |
| Projected target error and noise | `python reproduce/check_projected_target_error.py --out results/revised/projected_target` |
| Original benchmark campaign | `bash run_branch_aware_campaign.sh results/original_campaign 1` |
| Original tables and figures; execution check | `bash reproduce/run_all.sh --jobs 1`; add `--smoke` for an execution check only |
| Original fixed-support superunit study | `python reproduce/run_superunit_experiment.py --jobs 1 --outdir results/original_superunit` |
| Clean oracle order sensitivity | `python reproduce/run_local_order_identifiability.py --out results/original_order` |
| Fixed-test variance, operator convergence and nonlinear bias | `python reproduce/check_variance_scaling.py`, `python reproduce/check_operator_convergence.py`, `python reproduce/check_nonlinear_bias.py` |
| Corrected directional 2D study | Follow the [2D guide](../two_dimensional/README.md), including its current archive paths |
| Adapted Yu comparison | Install `requirements_yu2025.txt`; follow the [adapter guide](../docs/YU2025_BASELINE_INTEGRATION.md) |

`revision_riesz.py`, `revision_independent_noise.py`, `revision_branches.py` and the original table emitters remain available to reproduce their documented historical protocols. The earlier independent-noise control is a provenance source reused in the primary cohort, not another independent sample. `--fast` and `--smoke` results are not publication-budget evidence.

## Frozen-soil fits

```bash
python scripts/fetch_benchmark_data.py --with-frozen-soil
python real_data/frozen_soil_creep_weak.py --data-dir external_data/frozen_soil --outdir results/frozen_soil_creep
```

The output contains both prescribed Kelvin-model fits. The reference is `reference_results/frozen_soil/frozen_soil_creep_summary.csv`; [measurement instructions](../external_data/frozen_soil/README.md) identify the raw observations and hashes.

## Figures

From the repository root, run:

```bash
python scripts/fetch_benchmark_data.py
python -m reproduce.make_graphical_overview
python -m reproduce.render_archived_paper_figures
```

The two renderers write Figures 1–4 to `results/figures/` in PDF and PNG format. Figure 1 uses the fetched FADE field, the archived support curve, twenty-seed recovery records and the corrected 2D fit. The other figures use archived CSVs and the synthetic Burgers field. The manuscript package supplies the separate conceptual graphical abstract. `revision_temporal_profiles.py` renders the temporal score profiles. `PYTHONPATH=. python reproduce/make_figures.py --figdir results/recomputed_figures` recomputes the original figure inputs and requires LaTeX with `dvipng`, `type1cm.sty` and `type1ec.sty`. The archived renderer uses Matplotlib fonts. Both original figure renderers accept `--only robustness`, `--only pareto` and `--only burgers`.
