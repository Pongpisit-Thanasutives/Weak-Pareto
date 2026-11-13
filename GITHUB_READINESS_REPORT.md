# Release scope and data provenance

This directory is prepared as a repository root. [README.md](README.md) gives instructions for local setup and testing. [TEST_RESULTS.md](TEST_RESULTS.md) records checks actually run.

The release includes independent-noise Riesz reproduction, complete branchwise calibration, explicit identity-ambiguity reporting, matched denoising controls and a frozen twenty-seed confirmation, excitation tests and the supplementary selector APIs. Numerical prediction failures are explicit; unsupported candidates are not silently discarded. Calibration requires additional observations and prescribed initial data. [API reference](docs/API_REFERENCE.md) · [Additional selectors](ADDITIONAL_SELECTORS.md)

| Material | Source and release scope |
|---|---|
| Authors' code and synthetic generators | [MIT licence](LICENSE), from the [authors' repository at commit `8aa6c1b`](https://github.com/Pongpisit-Thanasutives/Weak-Pareto/blob/8aa6c1bce6da4e696671c323b12348e0ecc36b96/LICENSE). |
| ADE and FADE input fields | Fetched from the declared upstream commit with SHA-256 verification; see [data instructions](data/README.md). |
| Frozen-soil observations | Optional separately acquired inputs; see [source and verification instructions](external_data/frozen_soil/README.md). |
| Adapted Yu comparison | Self-contained attributed adapter; upstream source obtained separately. [Source notice](external_baselines/yu2025/NOTICE.md). |
| Plotting-style fallback | Adapted SciencePlots style with its [MIT notice](reproduce/styles/SCIENCEPLOTS_LICENSE.txt). |

Historical defaults and results are retained for reproducibility. The [evidence index](RESULTS_STATUS.md) separates current primary results from superseded shared-stream and earlier smoothing/branch outputs. New experiments should follow the [once-noised-field recipe](docs/API_REFERENCE.md#independent-measurement-noise). The archives include per-run configurations and provenance; package hashes are supplied in `PACKAGE_SHA256SUMS.txt`.

The public tree supplies hashes and local reconstruction instructions for the 75 FADE input archives used in the matched smoothing, confirmation and NLM follow-up experiments. These archives contain clean, noisy or filtered copies of the external field. Fetch the source data and run `python scripts/restore_fade_inputs.py` using the versions in the README. The fits, summaries and source snapshots are included.
