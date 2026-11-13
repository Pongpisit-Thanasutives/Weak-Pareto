# Controlled supplementary selectors

`reproduce/revision_additional_selectors.py` tests three alternatives using the publication DE budget (24 generations, population multiplier 7). Run from this directory with one BLAS thread:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python reproduce/revision_additional_selectors.py --stage all
```

Use `--stage grid`, `--stage stability`, or `--stage family` to run one comparison. The default seeds are 0–4 for grid/stability and 0–19 for family selection. The family sample was expanded from the initial five-seed run on the basis of its low runtime, before inspecting the family outcome summary; the final 20-seed size was then fixed. Results are checkpointed under `results/revised/additional_selectors`; archived reference results are never overwritten. Use a fresh output folder after changing a protocol.

## Fixed order grid

FADE at 10% measurement noise, with both methods restricted to at most two terms and powers `{0,1,2}`. `ExhaustiveTwoTermGridOptimizer` enumerates every distinct one-/two-column subset on the declared order grids. Temporal branches stay separate. Spatial integer anchors 1 and 2 are included because the continuous method also admits them; benchmark-specific fractional orders are never inserted. The same weak rows, split, normalized ridge regression, duplicate-order penalty, Pareto selector, contribution pruning, and exact full-row coefficient refit are used in both arms. Exact-order polishing is disabled in both, so the grid arm remains on its declared grid. Enumeration minimizes the penalized score separately within each temporal branch and power pattern; the default unpenalized validation score then compares branches and patterns. It is not a single global penalized objective across all branches. The grid search is exhaustive only for this two-term controlled comparison; the full publication method allows four terms. Runtime includes feature-bank construction and fitting.

## Stability selection

FADE and space-Riesz at 10% noise use three test-width scales `{0.8,1.0,1.2}` and two row-split/search seeds per scale. One measured field is frozen per dataset/seed, verified by SHA-256, and only test width and the split/search seed vary. All six fits use the full continuous method with maximum four terms. Riesz measurement noise has a separate seed namespace from the initial-field generator.

The prespecified consensus rule votes for canonical powers, temporal branch, and identity/positive-order flags. Ties prefer fewer terms and then lower median validation score. Within the winning group, orders are coordinatewise medians and coefficients are refitted exactly using all default-width weak rows. This is a descriptive consensus of six fitted models, not a calibrated probability of support recovery. The default-width first replica is the paired baseline. Complete recovery and order errors are reported alongside support recovery; averaging cannot resolve absent information.

## Spatial-family selection

Space-Riesz at 5% and 10% noise compares the Riesz and directional periodic families. Both candidates use linear powers `{0}`, up to four terms, and identical search/selection settings. This is a controlled linear-family comparison, not general automatic family discovery.

After fitting, both equations predict the same independently measured calibration trajectory from an independently known prescribed initial field (constant plus Fourier modes 2, 4, 7, and 11) and explicit zero initial rate. Positive-time relative field error against the noisy calibration observation selects the family. Score gaps at most 1e-8 are flagged as numerical ties and are not counted as successful family identification, since the families coincide at even integer orders. Clean calibration error is stored only as a diagnostic and does not select a model. Calibration is selection data; it is not an untouched final prediction test. The richer calibration field is additional information, not an improvement obtained from the original trajectory alone. No true support, order, or coefficient is passed to either candidate fit or selector.

`select_family_by_calibration` accepts fitted model dictionaries and a `branch_validation.CalibrationTrajectory`; it requires all candidates to be scored. Unsupported equations or numerical prediction failures raise an error instead of silently removing a competitor.

The tests in `tests/test_supplementary_selectors.py` compare vectorized exhaustive results with direct enumeration, verify identity-aware consensus, and check common-field family comparison.
