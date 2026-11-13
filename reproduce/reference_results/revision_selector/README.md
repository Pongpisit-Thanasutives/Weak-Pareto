# Elbow selection and fitted order sensitivity

Run from the Supplementary_Code directory:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python reproduce/revision_selector.py
```

The four original benchmarks are evaluated at 10% multiplicative-uniform noise, seeds 0–4. Fixed-power candidates for the same field and seed can be reused because the two-point margin is used only for stopping and final selection. Each margin runs the complete published procedure, including those stopping decisions, Pareto filtering, pruning and exact-order polishing. Space-Riesz per-seed selected models were already archived for the three margins in `../elbow_margin_sensitivity/rd_space_full_selector_10pct.csv`. To repeat these computations, pass `--rerun-space-rd --outdir /path/to/fresh/output`. The new fits in this revision may differ in continuous parameters from the original numerical environment. Read the per-seed file for actual fitted values.

For the default margin of 0.15, the diagnostic evaluates the largest positive order among the fitted linear terms. Other orders, the selected temporal branch and the fitted support are held fixed. Exact columns and all weak rows of the corresponding noisy field are used. The column derivative uses a centred difference of step 0.0001 in the interior or a one-sided interval at an active order bound. The SVD projection is identical to the clean-support diagnostic. If there is no positive fitted linear term, the diagnostic is absent. Its value is conditional on the selected model, including any incorrectly selected terms.

`per_seed.jsonl` records final support, orders, structural recovery and selection source for all margins, plus fitted sensitivity at the default margin. `summary.csv` aggregates recovery counts and the median and range of available sensitivities by benchmark. `protocol.json` records the runtime versions. Discovery and scoring use the publication settings; no support information is supplied to the plug-in diagnostic.
