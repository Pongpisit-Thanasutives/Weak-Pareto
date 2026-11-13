# Paired Riesz windows with separate measurement noise

This sensitivity check repeats the two 5% noise conditions at the original and fourfold observation windows. Each of the 20 initial fields, weak test grids, time steps, operator families, search budgets, row-split seeds and optimisation seeds is the same as in the original Riesz comparison. The only change is the noise generator's seed. It is the unsigned 64-bit integer produced by `SeedSequence([seed, 20261103]).generate_state(1, dtype=uint64)`. Both horizons use this same seed. The driver checks the common prefix of the noisy observations and saves hashes of the full clean and noisy arrays so that each fitted input can be verified.

The records in `runs/` use the original explicit weak-row discovery engine. They include the initial-field/optimiser seed (`seed`), the new measurement seed (`measurement_seed`), the selected equation and model criteria. The paired horizons are 1 and 4 for the space-fractional system, and 3 and 12 for the time–space system. In `summary.csv`, each noisy condition has 20 runs. `operator_structure_ok` counts complete recovery; `support_power_ok` counts runs with the correct number of terms and powers. Summary intervals are 95% Wilson intervals for each marginal proportion.

From the supplement root, run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python reproduce/revision_independent_noise.py --workers 4
```

Outputs go to `results/revised/independent_noise/`. Use `--systems time_space` or `--seeds 0 1` for a smaller reproduction.

## Observed results

| System | Horizon | Correct powers and term count | Complete recovery | Mean maximum spatial-order error |
|---|---:|---:|---:|---:|
| Space | 1 | 20/20 | 0/20 | 0.331 |
| Space | 4 | 20/20 | 0/20 | 0.175 |
| Time–space | 3 | 20/20 | 4/20 | 0.302 |
| Time–space | 12 | 20/20 | 4/20 | 0.145 |

For time–space Riesz, seed 10 recovered the complete operator at both windows. Three seeds recovered it only in the short window and three only in the long window. The maximum spatial-order error decreased in 17 of 20 pairs.
