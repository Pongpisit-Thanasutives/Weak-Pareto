# Additional raw pointwise comparison

This follow-up uses the twenty archived FADE observations at 10% multiplicative-uniform noise (seeds 100–119). It was added after the paired comparison between raw weak fitting and pointwise fitting with Gaussian width 4. The original two-arm protocol, coefficient-error estimand and results are in `../revision_smoothing_confirmation/`.

For each seed the driver reads its original `inputs/seedNNN.npz`, uses the `observed` array directly, and copies the configuration from the corresponding Gaussian-4 pointwise run. The pointwise search, data split, pruning and exact all-row coefficient refit use the numerical implementation preserved in the original confirmation's `source_snapshot/`. Raw pointwise fitting uses no smoothing or order polishing. The final coefficients are refitted at the selected orders on all finite rows with column-normalized ridge parameter 0.001. No external data download is needed for this comparison.

All twenty fitted models selected one linear spatial term and the subunit temporal branch. Both support and complete recovery were 0/20 (95% Wilson interval 0.000–0.161). The branch was correct in 20/20 runs (0.839–1.000). The within-method fit residual was 0.8493 ± 0.0040, mean ± sample standard deviation. No run qualified for support-conditioned parameter-error reporting.

## Reproduce

Run from `Supplementary_Code/` with NumPy 2.3.5 and SciPy 1.17.0, as used in the original confirmation. These records were generated with Python 3.12.14. Each process uses one BLAS thread. The reported run used six independent workers, and `--workers 1` runs the same seeds sequentially.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python reproduce/revision_raw_pointwise_followup.py --workers 6
```

The command writes to `results/revised/revision_raw_pointwise_followup/` and checkpoints each seed. `--out` selects a different directory outside the reference archives. The driver verifies the original inputs, frozen numerical sources and per-seed configurations, and refuses to resume a checkpoint from a different environment.

`runs.jsonl` contains the selection-stage models, per-size best candidates, Pareto front, final refits and metrics. `per_run.csv` reports the recovery flags and residuals. `aggregate.json` uses all twenty seeds as the denominator and reports Wilson intervals. `manifest.json` records the driver, original source and input hashes. `verification.json` reports pairing and independent reconstruction checks. `SHA256SUMS` covers the contents of this directory.
