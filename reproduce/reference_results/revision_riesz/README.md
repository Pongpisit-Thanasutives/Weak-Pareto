# Paired Riesz observation windows and spatial operator families

Run from the supplementary-code root. Use a fresh output folder to regenerate the experiment independently.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=.
python reproduce/revision_riesz.py --workers 4 --out results/riesz
```

For an individual stage, use `--stage horizon`, `--stage family` or `--stage diagnostics`. Run the diagnostics after the full fits to populate the identity-substitution analysis.

## Protocol

The main experiment uses the one-dimensional publication settings: Gaussian windows, separately optimised temporal branches, 47/59 nominal temporal/spatial order nodes, DE population multiplier 7 and 24 generations, powers 0–2, maximum size 4, ridge 0.001, two-point margin 0.15, and the existing pruning, polishing and full-row refit. The original protocol restarts the same random-number stream for the initial-field perturbation and the measurement noise and uses the same run seed for the split and optimiser. The [independent-noise check](../revision_independent_noise/) changes only the measurement-noise stream. Distinct seeds are the replication units. The same run seed is used across the paired short/extended horizons, which also share their clean field and noisy measurement prefix. Positive-noise runs use seeds 0–19. The clean control uses seeds 0–4.

The primary change is observation time: space-Riesz T=1 or 4, time–space Riesz T=3 or 12. With 89 or 79 short time intervals, fourfold horizons have 356 or 316 intervals and retain the original time step. The spatial grid, coefficients, candidate set and spatial tests stay fixed. Both Gaussian widths are held at the short-window settings. The extended temporal centres span the same relative density in physical time between the first and last admissible centres. Wider observation windows consequently contain more measurements and more weak equations.

The Riesz and periodic directional families are fitted to the identical space-Riesz realization at T=4. In the fixed-support profile, exact integer time, an identity term and one noninteger-order term are declared. A 61-point scan of the positive order range followed by bounded refinement and training-row ridge fitting isolates the effect of the spatial family. The clean field is used to assess numerical accuracy and same-initial-condition reconstruction after fitting; model choice uses the noisy-field validation score. The `wrong_family` directory also contains complete unrestricted selections for five seeds at each of 0%, 5%, 10%. An estimate from the wrong spatial family cannot count as a complete recovery even when its numerical order is close.

## Data files

- `runs/*.json` contains input hashes, configuration, selected coefficients, powers, orders, evaluation metrics, size-by-size fits and Pareto sizes.
- `summary.csv` gives integer counts, 95% Wilson intervals, conditional parameter errors, exact identity frequencies and temporal bound hits. A boundary hit means an estimate within 0.00001 of a declared endpoint. Since time–space Riesz admits exact integer time at its upper endpoint, `lower_temporal_bound_hits` is also provided separately.
- `window_geometry.csv` contains relative endpoint evolution (per-seed field norm), attenuation/amplification in initial modes 1–3 and the true-support normalised weak-design sensitivity. The reported near-exact reference check for seed 0 uses the exponential solution for integer time and the independent Mittag–Leffler modal solution for subunit time. Negative eigenvalues use the positive Laplace-density integral, positive eigenvalues a convergent small-argument power series.
- `family_profiles.csv` records selected positive order, signed deviation from 1.65, coefficients, internal validation residual and relative clean-field error for each matched/mismatched pair. Field error is same-IC reproduction; independent prediction is a separate experiment.
- `identity_substitutions.csv` checks two-term, two-linear-power models from the complete search when the smaller fitted positive order lies in (0,0.5]. Replace that column with the identity, refit both coefficients on identical training rows and compare the normalised validation residual on the same rows. These are post-selection diagnostics. The interval flags near-identity fits without restricting the search. The function `identity_substitution_scores(bank, selected, train_rows, val_rows, ridge)` applies the same check to a fitted Riesz model without access to its generating equation.

## Numerical implementation

Every published discovery fit uses the same explicit weak-row engine as the original supplement (`WeakFractionalFeatureBank`, `build_best_subset_pareto_problem`, `run_best_subset_pareto_de`). Both the ordinary and alternate-family full-selector runs include the original exact-order polishing and final coefficient refit. The per-run files report the installed versions in `environment.json`. Optimiser seeds are deterministic within an environment; small changes in numerical libraries can change which of two nearly equivalent models is retained.
