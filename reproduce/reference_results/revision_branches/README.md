# Temporal-branch calibration and prediction

Run the fixed-support control from the supplementary-code root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python reproduce/revision_branches.py
```

The control estimates one spatial order and coefficient on each of the three temporal branches using the same training field and weak-row train/validation split. The spatial family and the number and powers of terms are supplied. The fit, noisy calibration and final test trajectories have different prescribed initial conditions. The clean final test field is used only for scoring the frozen candidates. All three truths use identical spatial dynamics and spatial mode patterns within each trajectory type. The clean runs vary the split and optimiser seed only. At positive noise the training and calibration streams are independent; the same training and calibration noise draws are paired across true temporal orders.

- `candidates.csv` contains all three candidate fits per truth, noise level and seed with the validation-score numerator and target variance, signed order error, branch bound and common-field scores. The reported parameters are the training-row fits at the selection stage; no full-field postfit is used.
- `summary.csv` gives the branch counts, 95% Wilson intervals, signed temporal-order errors, numeric operator recoveries (branch and both orders within 0.15 of truth), boundary hits and median held-out field errors. The clean Wilson intervals describe variation of the split and search, not replications of clean trajectories.
- `manifest.json` records noise levels, seeds, mode amplitudes/phases, known initial rate for superunit candidates, and the prespecified near-tie factor. The common criterion predicts a separate trajectory using its prescribed initial field and compares predictions with noisy observations at positive times. A third initial condition, withheld during all selection, is scored against its clean reference. Ground-truth solutions are computed by inversion of the modal Laplace transform; the independently evaluated modal series is checked against them. Large alternating series terms are evaluated by Laplace inversion.

For the independent test on unrestricted discoveries, first generate the 20 original-window 5%-noise space-Riesz fits with the authoritative explicit-row engine described in `../revision_riesz/README.md`, then run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python reproduce/revision_prediction.py
```

The predictor reads only the authoritative explicit-row results under `revision_riesz/runs` and verifies the system, horizon multiplier, noise and seed before scoring. Each output row links the input JSON bytes and the fitted model parameters to their SHA-256 digests. This test evaluates every prespecified seed (0–19) using a new field with mean 0.6 and spatial modes 2, 4, 7 and 11. Each selected equation, with the coefficients and orders fitted in the Riesz campaign, is frozen before the new trajectory is scored. Scores use positive-time field error. The state-change relative error is the field error divided by the persistence error on the same reference. The summary reports attempted predictions, finite predictions, all failure statuses in the per-seed CSV, and the numerical discrepancy of the true-parameter solver.
