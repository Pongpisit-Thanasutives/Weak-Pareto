# Local spatial-order identifiability reference outputs

These files support the manuscript's support-conditioned spatial-order
diagnostic. Reproduce from the `Supplementary_Code/` directory with:

```bash
PYTHONPATH=. python reproduce/run_local_order_identifiability.py
```

The calculation fixes the true active support, temporal branch/order, and all
other spatial orders. It evaluates the principal fractional spatial order on
the exact weak features, refitting all active coefficients with the manuscript's
ridge fit and validation split.

Files:
- `sensitivity.csv`: local weak-design sensitivity and supporting diagnostics.
- `fixed_support_per_seed.csv`: per-seed profiled order estimates.
- `fixed_support_summary.csv`: aggregate errors by benchmark and noise.
- `profile_grid.csv`: complete profiled objective curves.
- `table_local_order_identifiability.tex`: manuscript table body.
- `self_check.json`: step-halving and variable-projection identity checks.
- `environment.json`: software/environment provenance.

The auxiliary directional single-term spectral statistic omits the unpaired Nyquist mode on real even grids. The weak-design sensitivity uses all modes of the real implemented operator.

The diagnostic is local and support-conditioned. It is not a claim of global
identifiability or support-selection consistency.
