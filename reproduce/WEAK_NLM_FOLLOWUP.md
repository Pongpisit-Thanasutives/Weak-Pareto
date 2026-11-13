# Fixed NLM preprocessing for Weak-Pareto

This focused experiment asks whether the coefficient-error reduction seen with
one non-local-means (NLM) setting in the five-observation denoising sweep persists
on the twenty observations already used for the raw-weak/Gaussian-pointwise
confirmation. It is a subsequent exploratory comparison, not a new denoiser
search or part of that confirmation's original prespecified primary analysis.

## Fixed protocol

- Use precisely the stored FADE fields at 10% multiplicative uniform noise,
  seeds 100--119, from `reference_results/revision_smoothing_confirmation/inputs/`.
  The original observations and numerical source are verified against archived
  SHA-256 checksums. No observation is regenerated or noised again.
- Apply `smooth_observation(observed, "nlm")` from the original archived source.
  This is the same configuration as the five-observation sweep: scikit-image
  0.25.2, patch size 5, search radius 6, eight-node halo with edge extension in
  time and periodic extension in space, robust standardisation, the declared
  noise-level estimate, fixed filter strength, no clipping, and mean restoration
  after cropping. No fallback denoiser is permitted.
- Copy each original raw-weak search configuration and seed. Retain the prescribed
  weak test windows, support cap, search budget, selector and ridge coefficient
  fit. Disable extra Gaussian smoothing and order polishing. Refit coefficients
  at the exact selected orders on all valid rows, without changing structure.
- Freeze the protocol, numerical source and driver before fitting. There is one
  new fit per observed field, with no tuning, seed selection or extra replication.
- Retain all identification failures in recovery counts. Report order and
  coefficient errors conditional on correct support; a failed identification is
  never assigned zero error. Execution errors stop the experiment.

## Comparisons and uncertainty

Re-use both original comparator records without modifying or refitting them.
Every comparison is paired by the observed-field hash. Report support, temporal
branch and complete-operator recovery across all twenty fields using the existing
definitions and order tolerance 0.15. Report Wilson 95% intervals for these counts.

For each comparator, report its maximum relative coefficient error minus the
NLM--Weak error on pairs where both recover support. Positive differences favour
NLM--Weak. Mean differences and paired-t 95% intervals are exploratory and are
not adjusted for the two comparisons. Report exclusions and descriptive order
and coefficient-vector errors. These observations are noise replicates of one
trajectory; they do not establish an optimal denoiser or general superiority.

## Reproduce

From the project root, install `requirements-denoising.txt` and use the NumPy and
SciPy versions in the parent archive (2.3.5 and 1.17.0). Run in a fresh Python
process so the archived numerical modules are imported before any current ones:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python reproduce/revision_weak_nlm_followup.py --prepare-only
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python reproduce/revision_weak_nlm_followup.py --workers 4
```

`--workers` changes only the number of independent one-thread processes. The
default is one. Results are written to `results/revised/revision_weak_nlm_followup/`
and can resume without rerunning completed fits. A changed source, protocol,
environment, parent input or checkpoint configuration is rejected. Existing
reference archives are read-only to the driver.
