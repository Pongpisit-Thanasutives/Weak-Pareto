Temporal branch revision work

Public optional API: Supplementary_Code/branch_validation.py
  discover_temporal_branch_candidates(bank, config)
    Full support/order search, elbow, pruning and exact refit inside each branch.
  CalibrationTrajectory(t, x, observed, initial_field, initial_rate)
  select_branch_by_calibration(candidates, calibration, expected_modes=...)
    Compare every branch finalist on the same independently observed field.
  predict_periodic_linear(model, t, x, initial_field, initial_rate=..., space_kind=...)
    Periodic Riesz and directional Fourier p=0 equations; explicit unsupported
    nonlinear/error failure, no candidate dropping. Negative-axis Laplace
    inversion, analytic integer propagation, guarded complex Mittag-Leffler
    series. Known prescribed initial conditions are required in these tests.

Drivers:
  reproduce/revision_common_field.py
  reproduce/revision_temporal_profiles.py

The profiles are oracle true-support diagnostics with exact weak operators.
The common-field experiment's unrestricted arm does not use support, order or
coefficient truth in fitting or ranking. Truth only generates clean reference
fields and labels post-hoc branch success. A third field is evaluated only
AFTER branch selection. One-trajectory behavior and historical files untouched.

Meaningful solver/API regression tests: tests/test_branch_validation.py
Final result: 15 passed (12 new tests plus 3 existing forward-validation tests; system Python, BLAS/OMP/MKL single-thread).

Completed results:
- common_field/: 20 unrestricted space-Riesz fits at independent 5% noise;
  all 3 branch finalists archived; linear comparison eligible in 2/20 only.
- common_field_linear/: 20 matched p=0 fits, no fixed support/orders; common
  calibration selects true branch17/20 versus0/20 internal branchwise.
- common_field_controls/:60 one-term controls at5%,20each truealpha.82,1,1.65.
  Correct branch internal→calibrated:20→20,4→20,0→9. Superunit failure retained.
- temporal_profiles/: exact-feature true-support profiles, both Riesz systems,
  noise2/5%,seeds0/1;4noise arms; numerator, centered denominator, score and
  analytical heteroscedastic target/residual/covariance diagnostic terms.
- summary.csv/json: combined report data; findings.tex: insertion-ready prose.
- mathematical_scope.tex: exact covariance-aware identities and caveats.

Verified tests:13passed in7.96s, test_branch_validation.py (10new) plus the
existing test_revision_branch_prediction.py (3). Matplotlib figure PNG reviewed
for legible titles, labels, branch breaks and complete legend.

Reproduction commands from Supplementary_Code (set OPENBLAS_NUM_THREADS=1,
OMP_NUM_THREADS=1,MKL_NUM_THREADS=1,PYTHONPATH=.):
python reproduce/revision_common_field.py --out results/common_field
python reproduce/revision_common_field.py --linear-only --out results/common_field_linear
python reproduce/revision_common_field.py --controls --out results/common_field_controls
python reproduce/revision_temporal_profiles.py --out results/temporal_profiles

These new controls use independent measurement seeds and complete final refits;
they do not overwrite the older revision_branches experiment or its counts.

Final extension: controls at0% and1% added (60 fits each), bringing total to220 fits /660branch finalists. Canonical archives are reference_results/revision_branch_calibration and reference_results/revision_temporal_profiles. Independent read-only review checked truth-free ranking, all-branch retention, calibration/test separation, rate handling, and covariance/centering. Three input/API edge cases corrected; all experiment results unchanged.
