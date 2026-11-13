# Additional selector reference results

This immutable archive contains the controlled supplementary experiments described in `ADDITIONAL_SELECTORS.md` and reproduced by:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python reproduce/revision_additional_selectors.py --stage all
```

The driver writes to `results/revised/additional_selectors`, not this archive.

- Fixed-grid versus continuous: FADE 10%, five paired seeds, equal two-term cap; ten fits.
- Stability: FADE and space-Riesz 10%, five observed fields each, three widths and two row-split/search seeds; sixty full continuous fits, ten median-order refits. One field per seed remains frozen.
- Spatial family: space-Riesz 5% and 10%, twenty paired seeds per noise level, Riesz versus directional candidates; eighty linear fits and forty observed-field choices.

Each fit stores configuration, measurement-field SHA-256, selected model, and recovery metrics. Family fits also store the independent calibration-field hash and observed/clean diagnostic field errors. Only observed error selects a family. Grid and stability errors condition on support recovery; family order errors additionally condition on choosing the correct family. Numerical family-score ties at 1e-8 are flagged, with none in this archive.

The environment is Python3.12.14, NumPy2.3.5, SciPy1.17.0 with one BLAS thread. See `verification.json` for field-pairing checks, final-solver checks, independent agreement with primary Riesz fits, and test results. The parent package SHA-256 manifest covers this archive.
