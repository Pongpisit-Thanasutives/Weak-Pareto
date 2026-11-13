# Primary two-term Riesz challenging case

This archive replaces the two-term Riesz rows of the historical Appendix E comparison with independent measurement noise. The two ADE rows are unchanged. `ade_provenance.json` records their source table and SHA-256.

The default and adjusted settings each use seeds 0–4 at 10% multiplicative-uniform noise. They retain the original clean-field seeds, grids, order ranges, optimizer budgets, splits and settings. The adjustment restricts powers to `{0}` and uses the original AIC-type selector. At each seed, both settings receive the identical field after noise is applied once using the uint64 seed from `SeedSequence([seed, 20261103])`. Discovery then uses `noise_percent=0`, retaining the original search/split seed. Per-run files include the clean and observed field hashes, complete effective configuration, selected equation and metrics.

The default selects one linear term in all five runs and has 0/5 support and complete recovery. The adjusted setting gives 3/5 support and 0/5 complete recovery. All ten fitted temporal branches are subunit, although the true temporal operator is integer. Conditional parameter summaries use only the three support-matched adjusted fits; residual summaries use all five fits in each setting.

Reproduce from the code root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
python reproduce/revision_two_term_riesz.py --out results/revised/primary_two_term_riesz --workers 2
```

Historical same-seed defaults remain available for reproducing old results. For new synthetic comparisons, generate a clean field, apply independent measurement noise once, and disable further noise injection in every method. See the primary Riesz reproduction drivers for the declared seed namespace.
