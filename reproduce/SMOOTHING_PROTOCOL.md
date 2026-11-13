# Matched denoising comparison

`revision_smoothing.py` extends the original Gaussian comparison without modifying
its archive. All seven arms were declared before these runs: Gaussian widths
0, 1, 2, 3, 4, and 6 grid steps in both axes, and one non-local-means (NLM) arm.
The experiment uses FADE at 10% multiplicative uniform noise, seeds 0–4. Every
seed/arm sends one identical array to both the pointwise and weak pipelines;
input-array SHA-256 hashes and the clean, observed, and filtered arrays are saved.
Neither method adds noise or denoises a second time.

Install the additional denoiser dependency and run from the repository root:

```sh
python -m pip install -r requirements-denoising.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python reproduce/revision_smoothing.py
```

The command uses one worker, updates its checkpoint after each paired run, and
checks its environment, settings, and source hashes before resuming. To use a
different environment or protocol, select a fresh directory with `--out`.
`aggregate.csv` and `aggregate.json` summarize `runs.jsonl`. Each run also retains
the complete selected model, selection-stage metrics, final exact-refit model,
and support-size sweep. Core sources must remain unchanged during a run.

## Fixed denoiser settings

Gaussian filtering uses edge extension in time and periodic extension in space.
NLM uses the same physical boundary extensions via an eight-node halo: its patch
radius is 2 and search radius is 6. The internal reflected outer boundary lies
outside the patch/search neighborhood of every retained sample. NLM comes from
`denoising.py` and `skimage.restoration.denoise_nl_means` in scikit-image 0.25.2,
with fast mode, patch size 5, search radius 6, robust standardization, and
`h=max(0.6*sigma_scaled,0.03)`. Percentile clipping is disabled; after cropping the
halo, the original observed mean is restored. A missing NLM backend raises an
error: this arm cannot fall back to Gaussian smoothing.

For the declared law `observed = clean*(1+rho*Z)`, where `Z` is uniform on [-1,1],
`rho=0.10`, the NLM absolute noise estimate is

```
sigma = rho * sqrt(mean(observed**2) / (3*(1 + rho**2/3)))
```

This is an observed-data plug-in estimate of the global additive noise RMS. It
includes the nonzero field mean and corrects the observed second moment for the
known multiplicative noise variance. Earlier `denoising.py` versions used the
centered field standard deviation, which underestimates noise when the field
mean is nonzero. The new estimate corrects that calibration. NLM still assumes
one global noise scale; the observations are heteroscedastic. This single fixed
arm does not establish optimal performance of NLM or of all possible denoisers.
No width, NLM parameter, or arm is chosen using truth or recovery outcomes.

## Matched selection and final coefficient fitting

Both pipelines use the same temporal/spatial order intervals and grids, powers
{0,1,2}, maximum support 4, automatic stopping, elbow margin 0.15, differential
evolution budget (`maxiter=24`, `popsize=7`), and per-seed search settings. Weak
tests use the paper budget. Order polishing is disabled for both pipelines.
Both retain their own geometrically appropriate regression rows.

Selection uses training-fitted coefficients and interpolated derivative banks.
After selection, coefficients are refitted for **both** pipelines using direct
operator evaluations at the selected orders and all finite regression rows,
with column-normalized ridge 0.001. Orders, support, and selection-stage
training/validation scores remain unchanged. The earlier comparator's strong
pipeline retained its training coefficients; the new matched refit removes
that difference. The archive separately reports:

- the selected model and its original training/validation metrics;
- the selected model's all-row residual using interpolated operators;
- the final coefficients and all-row residual using exact selected orders.

All-row residuals are in-sample fit diagnostics, not held-out prediction errors.
Weak and pointwise residuals use different rows and should only be compared
within the same formulation. Support recovery requires the correct term count
and nonlinear powers. Complete operator recovery additionally requires the
correct temporal branch and order errors no larger than 0.15. Order and
coefficient errors are summarized only for runs with correct support; missing
values for support failures do not mean zero error. Complete recovery does not
impose a coefficient-error cutoff.

## Independent distortion diagnostic

To measure smoothing distortion, each arm is applied separately to the noiseless
field. For NLM, the absolute sigma is frozen at the observed-data estimate;
other operations follow the same deterministic denoiser. The quantity
`||filter(clean)-clean||/||clean||` is saved as
`noiseless_filter_distortion_rel_l2`. This quantity is distinct from the noisy
input error and from `||filter(observed)-clean||/||clean||`, both also reported.
The noiseless field is used only to report diagnostics, never to tune or choose
the denoiser. In particular, the raw arm has exactly zero noiseless distortion
although its observed-field error is nonzero.

Tests in `tests/test_revision_smoothing.py` verify the noise calibration,
boundary rules, deterministic pairing, real NLM backend and failure behavior,
noiseless distortion, direct pointwise operators, and common all-row refits.

## Archived source and backend correction

The fixed reference archive is
`reproduce/reference_results/revision_smoothing_matched`. Its `source_snapshot`
preserves the numerical sources used for the 70 fits. After those fits, an
unrelated backend-reporting defect was corrected: an explicit wavelet request
now raises if its backend is missing; hybrid methods retain a Gaussian fallback
and report that effective backend and its failure reasons. All 35 Gaussian/NLM
input arrays were regenerated with the released code and matched the archived
arrays bit for bit (`post_run_backend_fix.json`). The fit results are unchanged.

To reproduce the frozen numerical sources from the repository root, with the
benchmark data installed, use a fresh output directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=reproduce/reference_results/revision_smoothing_matched/source_snapshot \
  python reproduce/reference_results/revision_smoothing_matched/source_snapshot/reproduce/revision_smoothing.py \
  --out results/revised/revision_smoothing_snapshot_replay
```

The original width-0/1/2 comparator archive remains separate and unchanged.

## Separate confirmation after this sweep

The follow-up [twenty-seed confirmation](SMOOTHING_CONFIRMATION.md) fixes Gaussian width 4 after observing this sweep, before fitting any of its new seeds. It is a separate comparison on the same FADE trajectory and does not establish an automatic bandwidth-selection rule. The original seven-arm results remain unchanged and are not pooled with the new cohort.
