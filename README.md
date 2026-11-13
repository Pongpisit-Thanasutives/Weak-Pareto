# Weak-Pareto

Reference implementation for *Robust data-driven discovery of fractional differential equations via weak formulations and Pareto-based subset selection*, submitted to *Nonlinear Dynamics*. Authors: Pongpisit Thanasutives and Yoshinobu Kawahara. Correspondence: <pongpisit.thanasutives@riken.jp>. [Project repository](https://github.com/Pongpisit-Thanasutives/Weak-Pareto)

Weak-Pareto constructs weak regression equations from space–time observations, searches terms and continuous derivative orders, and selects a support from the validation-error versus complexity curve. The revised Riesz results use one primary protocol with independent initial-field and measurement-noise streams. Historical outputs remain available for provenance; they are identified separately in the [evidence index](RESULTS_STATUS.md).

## Installation and first run

From the repository root on Linux or macOS, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_benchmark_data.py
python -m pytest -q
python examples/tutorial_weak_pareto.py
```

The fetch script obtains the ADE and FADE fields at a fixed upstream commit and verifies their SHA-256 digests. For offline setup, place the original fields in `data/` and run `python scripts/fetch_benchmark_data.py --check-only`. Synthetic generators do not require these files. [Benchmark data](data/README.md) · [Optional frozen-soil observations](external_data/frozen_soil/README.md)

To reconstruct the 75 local FADE input archives used in the smoothing experiments, use the recorded NumPy, SciPy and scikit-image versions. The script verifies the generated files against the archived checksums. The fits and summaries are included in `reproduce/reference_results/`.

```bash
python -m pip install -r requirements-denoising.txt numpy==2.3.5 scipy==1.17.0
python scripts/restore_fade_inputs.py
```

The tutorial uses a small search budget and writes to `results/tutorial_weak_pareto/`. See the [worked notebook](notebooks/05_end_to_end_weak_pareto_tutorial.ipynb) for the weak library and support-size sweep. Launch Jupyter from the code root or `notebooks/`.

## Reproducing the paper

| Goal | Entry point |
|---|---|
| Locate manuscript evidence and per-run fits | [Result-to-script guide](docs/PAPER_RESULTS_GUIDE.md), [evidence index](RESULTS_STATUS.md) |
| Reproduce the primary Riesz protocol, branch controls, denoising sweep and excitation study | [Reproduction commands](reproduce/README.md) |
| Compare fixed-grid search, continuous stability and calibrated spatial families | [Additional selectors](ADDITIONAL_SELECTORS.md) |
| Render manuscript figures | [Figure instructions](reproduce/README.md#figures) |
| Run general method comparisons | [Benchmark guide](docs/RUNNING_BENCHMARKS.md) |
| Run the adapted Yu neural or Yu spline comparison | [Adapter guide](docs/YU2025_BASELINE_INTEGRATION.md) |
| Reproduce the corrected directional 2D implementation | [Two-dimensional guide](two_dimensional/README.md) |
| Fit the prescribed fractional Kelvin model | [Frozen-soil guide](external_data/frozen_soil/README.md) |

`primary_riesz/` is the source for current Riesz tables, representative equations, diagnostics and independent prediction; `primary_two_term_riesz/` supplies the separate two-term example. The revised branch-calibration and smoothing studies use `revision_branch_calibration/` and `revision_smoothing_matched/`, respectively. The separate twenty-seed confirmation is in `revision_smoothing_confirmation/`; its [frozen protocol](reproduce/SMOOTHING_CONFIRMATION.md) compares raw weak identification with pointwise identification at fixed Gaussian width 4. Subsequent comparisons use the same twenty archived observations: unsmoothed pointwise fitting in `revision_raw_pointwise_followup/`, and Weak-Pareto with the earlier fixed NLM configuration in `revision_weak_nlm_followup/`. The [NLM follow-up protocol](reproduce/WEAK_NLM_FOLLOWUP.md) distinguishes that exploratory comparison from the original confirmation. All are under `reproduce/reference_results/`. The [reproduction guide](reproduce/README.md) distinguishes complete reruns from explicit reuse of archived records.

The pointwise `vanilla_pareto`, fixed-grid `weak_grid_stridge`, and fixed-dictionary `weak_fixed_stability` methods remain available. The latter is different from the new repeated continuous-fit stability control. The adapted Yu comparison uses a finite-terminal spatial operator on periodic FADE data, so its recovery measure concerns agreement with the nominal equation.

## Using observations safely

Historical convenience defaults reuse `config.seed` for the generated initial field and measurement noise. For new synthetic experiments, draw the measurement noise once from an independent stream, supply that observed field to every method, and set `config.noise_percent=0.0` during fitting. Keep `config.seed` for the split and optimiser. With measured data, supply the observations directly with noise injection disabled. The complete [independent-noise recipe](docs/API_REFERENCE.md#independent-measurement-noise) works for both weak and pointwise fitting; convenience wrappers do not forward the weak bank's `measurement_seed` argument.

Optional [branch calibration and identity-ambiguity APIs](docs/API_REFERENCE.md#optional-temporal-branch-calibration) expose their additional-data requirements and limitations. The default one-trajectory selector remains unchanged. See also the [canonical configurations](docs/CANONICAL_CONFIGS_AND_TRACKING.md) and [notebook map](notebooks/00_notebook_map.ipynb).

The authors' code is under the [MIT licence](LICENSE). [Release notes](GITHUB_READINESS_REPORT.md) describe provenance and available checks; [TEST_RESULTS.md](TEST_RESULTS.md) records checks actually performed. The [data provenance notes](data/README.md) identify the external fields and their sources.
