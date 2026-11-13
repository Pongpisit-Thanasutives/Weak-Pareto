# Two-point elbow-margin sensitivity

This directory archives the paper-budget sensitivity analysis for the special
two-point elbow rule. Define

`Delta12 = log10(E1*) - log10(E2*)`.

The temporary c=2 decision clears margin `m2` when `Delta12 > m2`. The
manuscript uses `m2=0.15` and reports sensitivity at `0.10`, `0.15`, and `0.20`.
The c=2 candidate fields in `c12_per_seed.csv` are selection-stage fits from the
restricted c=1,2 fronts. They precede the full search and refinement reported in
Section 5.2 of the manuscript, so their parameter estimates can differ from the
final campaign estimates.

Files:

- `c12_per_seed.csv`: paper-budget c=1,2 validation fronts for all reported
  main-benchmark noise levels and five seeds, including the c=2 candidate and
  recovery diagnostics.
- `summary.csv`: benchmark/noise summaries and the number of c=2 decisions at
  each margin.
- `rd_space_c2_candidates_10pct.csv`: the five 10% space-fractional RD c=2
  candidates; all have the correct support/powers but fail complete operator
  recovery.
- `rd_space_full_selector_10pct.csv`: independent complete-selector reruns of the
  10% space-fractional RD benchmark at all three margins.
- `rd_space_full_selector_summary.csv`: those reruns summarised as 5/5, 3/5,
  and 1/5 support/power recovery, with 0/5 complete operator recovery at every
  margin.
- `environment.json`: environment metadata for the archived rerun.

To recompute the manuscript's 10% c=1,2 table:

```bash
PYTHONPATH=. python reproduce/run_elbow_margin_sensitivity.py
```

To reproduce the complete archived audit and the full-selector verification:

```bash
PYTHONPATH=. python reproduce/run_elbow_margin_sensitivity.py \
  --all-noise --verify-full-rd-space
```
