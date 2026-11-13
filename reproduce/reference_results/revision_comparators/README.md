# Paired strong-form comparison and marginal replications

Run from the supplementary-code root with the paper numerical environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python reproduce/revision_comparators.py --jobs 2
```

* `fade10` compares 10% multiplicative-uniform FADE fields from seeds 0–4. For each field the strong and weak frameworks use, respectively, pointwise and weak rows, identical declared candidate family and full subset search budget, and no local exact-order polishing. The weak method refits coefficients on all rows at the selected orders. The pointwise method scores the selected coefficients on all rows to compute its descriptive residual. This post-selection distinction does not change the reported support or fractional orders. The smoother is a separable Gaussian applied to the field before feature construction. Its standard deviations in grid samples are (1,1) in the primary analysis, (2,2) in the prespecified bandwidth sensitivity, and (0,0) in the raw reference. The FADE grid has time step 0.1 and spatial step 0.25. The filter uses SciPy’s default truncation at four standard deviations. Time uses nearest-endpoint extension, space periodic extension. No true coefficients, orders, or recovery outcomes enter bandwidth selection. The noisy field SHA-256 provides a pairing check independently of the filtered field.
* `fade20` repeats the original 20% perturbation on the same clean FADE field using both full publication pipelines for seeds 0–19, without preprocessing. Weak exact-order polishing is enabled.
* `superunit1` calls the original fixed-support superunit driver, using the paper settings with 1% multiplicative-uniform noise and both methods for seeds 0–19. Here the single linear term is specified and each method searches its fractional orders; support is fixed by design.

`per_seed.jsonl` contains the actual selected coefficients, powers/orders, recovery indicators and residuals. `e_beta` and `e_coefficient` are maximum matched-term absolute spatial-order and relative coefficient errors, respectively. All three parameter-error fields are conditioned on support/power recovery. Within-framework fit residuals use different row representations and should be compared only within a framework. `summary.csv` uses two-sided 95% Wilson score intervals for each seed-level event. The selected support is fixed in the superunit diagnostic, so its support interval has no inferential meaning. No centrewise independence is assumed. Timings are descriptive and depend on concurrent workload. The same seeds determine the noisy measurements and search initialisation within each experiment.
