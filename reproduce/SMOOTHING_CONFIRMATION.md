# Twenty new paired smoothing-confirmation seeds

This confirmation fixes the comparison before computing new results: weak
identification on raw observations versus pointwise identification after a
Gaussian filter of width 4 grid intervals in both coordinates. Width 4 came
from the earlier, separately reported sweep; it is held fixed here. The new
study uses seeds 100–119 only, never reuses or pools seeds 0–4, and contains
exactly 40 fits. It does not tune a denoiser, bandwidth, weak window, or search
setting on the confirmation results.

All twenty observations are independent multiplicative-uniform-noise draws at
10% on the same fixed FADE trajectory. Each pair shares one observation. Weak
input equals that raw observation; pointwise input is its fixed Gaussian
filter, with nearest-value extension in time and periodic extension in space.
Weak test windows retain the paper configuration. These are still method
hyperparameters: absence of external filtering does not mean absence of
regularisation or tuning choices.

Both arms have the same bounds, grids, powers, support cap, seed, selection
rules and differential-evolution budget (`maxiter=24`, `popsize=7`). Order
polishing is disabled. Both perform the same final coefficient refit at exact
selected orders over all finite rows with column-normalized ridge 0.001.
Original selection-stage coefficients/scores and the final refit are retained
separately. Weak and pointwise residuals describe different regression systems
and are not cross-method accuracy measures.

## Prespecified reporting

Support, branch and complete recovery use every one of the twenty seeds and
receive 95% Wilson intervals. Complete recovery uses the existing branch,
identity and absolute-order tolerance 0.15 requirements; it does not impose a
coefficient-error cutoff. Failed identifications remain in counts, models and
failure-seed lists; they are not replaced by zero errors. Numerical execution
errors halt the command instead of silently removing a trial.

The primary numerical comparison is the mean paired difference

```
pointwise Gaussian4 e_xi_max - raw weak e_xi_max
```

on seed pairs where both arms recover the correct support/powers. Positive
values favour raw weak. `e_xi_max` is the largest relative error among matched
coefficients, not the coefficient-vector norm. The archive reports every
included/excluded seed, the two methods' errors and their paired differences.
A two-sided paired-t 95% confidence interval uses `df = n_qualifying_pairs-1`;
no interval is computed for fewer than two qualifying pairs. This approximate
mean interval assumes independent pairs and is conditional on joint support
recovery. It does not account for generalisation to other trajectories.
Secondary temporal-order, spatial-order and coefficient-vector errors have
paired means and sample SDs without additional confidence intervals.

The frozen protocol, chosen before fitting, explicitly allows the possibility
that either method performs better, or that the interval does not resolve a
mean difference. The confirmation cannot establish an optimal pointwise
preprocessor, a tuning-free weak method, or universal method superiority.

## Run and audit

From the repository root, first prepare the frozen provenance if desired:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python reproduce/revision_smoothing_confirmation.py --prepare-only
```

Then run the same fixed protocol:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python reproduce/revision_smoothing_confirmation.py
```

Only one worker is used. There are no command-line switches for arms, seeds or
budgets. `--out` chooses a fresh output directory. The driver checks its
protocol, environment and source hashes on resume and retains a source
snapshot. `protocol_frozen.json` records that zero runs existed at freezing.
Each complete pair is checkpointed; its two inputs, common observation, clean
field and coordinate arrays are saved in one `.npz` file. All per-run models
and selection-stage metrics are in `runs.jsonl`; `per_run.csv`, `aggregate.json`
and `verification.json` provide concise summaries and integrity checks.

The reference archive is
`reproduce/reference_results/revision_smoothing_confirmation`; new calculations
are written to `results/revised/revision_smoothing_confirmation` by default.
The earlier smoothing archive remains unchanged. The new driver reuses its
numerical smoothing and exact-refit helpers, with no changes to core discovery
code. Tests in `tests/test_revision_smoothing_confirmation.py` check paired
observations, fixed filtering, exact refits, failure accounting, interval
arithmetic, immutable provenance and rejection of corrupted records.
