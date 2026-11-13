# Primary Riesz results

This archive is the primary independent-measurement-noise protocol. The original `revision_riesz` archive remains available as the historical shared-stream experiment. `revision_independent_noise` preserves the earlier 80-fit 5% control without changing its files.

The primary cohort has 220 fits. For each of the two systems it contains five clean replicates at each horizon, 20 noisy replicates at 2%, 5% and 10% in the short window, and 20 at 5% and 10% in the fourfold window. Measurement seeds are the uint64 outputs of `SeedSequence([seed, 20261103])`. Initial-field, split and search seeds retain their original values. Paired horizons use the same measurement seed. The 20 clean and 80 independent 5% records are copied byte for byte from the previous verified archives. The remaining 120 records are newly computed.

`reused_reference_provenance.json` gives each copied file's source and SHA-256. Reconstructed fields on the present runtime do not always reproduce the archived field byte hashes, even though the declared NumPy and SciPy versions agree. These records store hashes rather than their original field arrays, so elementwise differences cannot be measured from the records, and a platform explanation has not been proved. `diagnostics/field_replay_validation.json` therefore preserves both hashes and checks the exact weak residual of each saved equation against its recorded value, with absolute tolerance 1e-10 and relative tolerance 1e-8. This establishes numerical replay compatibility for that diagnostic, not bytewise equality. Newly computed fits retain strict field hashes. Predictions use the saved equation parameters on a newly specified initial field.

The `wrong_family` subdirectory contains 15 full-search directional-library fits on the corresponding long space-Riesz fields. Five clean fits are reused and ten noisy fits are recomputed with the independent stream. `family_pair_provenance.json` identifies the fields and numerical replay checks for both families.

The diagnostic files refresh the main five-seed 10% Riesz rows, the representative equations and forward errors, the fixed-support family profiles, the noisy fitted sensitivities, and the short-window fixed-support spatial-order profiles. The clean oracle sensitivities and clean fixed-support profiles are unchanged and remain in `order_identifiability`. `two_point_margins.csv` evaluates the stored one- and two-term fronts. `full_selector_margins.json` repeats the complete selector at margins 0.10, 0.15 and 0.20 and checks the default-margin result against the primary fit.

`identity_alternatives.json` exports the fitted low-order equation and its exact-identity alternative, each with coefficients refitted on all rows. Their validation scores use training-only coefficient fits. The documented default ambiguity flag requires a fitted smaller order in (0, 0.5], absolute column correlation at least 0.98, and a validation-score increase no larger than 5%. These are configurable diagnostic thresholds, not a probability or an automatic physical model choice. A physical prior is required to prefer identity or exclude genuine low positive orders. The reusable helper is `identity_ambiguity.compare_identity_alternative`.

`predictions` evaluates all 20 primary 5% short-window space-Riesz equations on the same untouched field specified by `revision_prediction.TEST_MODES`, without selecting models using that field. Every row records the source fit hash and fitted parameter hash.

Recompute from the code root with one BLAS thread:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python reproduce/revision_primary_riesz.py --out results/revised/primary_riesz --workers 2
python reproduce/revision_primary_diagnostics.py --fits results/revised/primary_riesz/runs --out results/revised/primary_riesz/diagnostics --workers 2
python reproduce/revision_prediction.py --fits results/revised/primary_riesz/runs --outdir results/revised/primary_riesz/predictions
```

Add `--reuse-reference` to the first command to reuse the explicitly identified reference records. Add `--allow-platform-roundoff` to prediction only if replaying those archived fits on a runtime with different field hashes. Outputs must remain outside `reference_results`, which the reproduction commands protect from modification.
