# Prespecified eight-mode Riesz control

This archive contains 160 paired noisy fits and four clean control fits from `reproduce/revision_excitation.py`. It changes only the initial spectrum of the two original Riesz benchmarks. The exact protocol is in `protocol.json`; full methodological details and interpretation are in `protocol_notes.md` and `supplement_text.tex`.

The primary `unrestricted` fit has no true-order information. The `oracle_time` diagnostic fixes the true temporal order and branch but retains the full RHS support, power and spatial-order search. It is not a proposed automatic correction.

Reproduce from the Supplementary_Code directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python reproduce/revision_excitation.py --workers 2 --out results/revised/excitation
```

The archived numerical runtime is recorded in `environment.json`: Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0. The driver source hash records the file executed for these fits. Physical grids, settings and seeds are recorded in every run. Reproduction commands refuse to write into the archived reference directory.

- `runs/`: selected model, complete search configurations, all fitted support-size candidates, recovery metrics, field hashes and elapsed time for every fit.
- `fields/`: original, broader-spectrum and independent-reference clean fields for each of the40 seed/system pairs; the actual observed fields for both noise levels and the clean controls; geometry and reference-discrepancy metadata.
- `summary.csv` / `summary.json`: support and complete counts, Wilson intervals, alpha ranges, and conditional errors. Fields explicitly labelled conditional use only support/power-correct runs.
- `per_run.csv`: per-fit metrics.
- `detail_summary.csv`: counts of one-term selection and identity substitution, conditional order/coefficient errors, and all-run fit residuals.
- `tolerance_rescoring.csv`: no-refit rescoring at common alpha/beta tolerances 0.05,0.10,0.15, always retaining strict operator-mode matching.
- `geometry_summary.json`: across-seed ranges and means for the true-support spatial sensitivity and field evolution.
- LaTeX files: concise manuscript table and text, plus fuller supplementary reporting.

The source driver produces the core experiment outputs. Author-facing snippets and secondary summaries can be regenerated without refitting using:

```bash
PYTHONPATH=. python reproduce/revision_excitation_report.py \
  --input reproduce/reference_results/revision_excitation \
  --out results/revised/excitation_report
```

The report command reads the immutable archive and writes only to the requested output directory.

Results are intentionally mixed. At 5% noise the space-Riesz complete count improves from 1/20 to 14/20 when the true temporal operator is supplied; at 10% all 20oracle fits underselect support. Unrestricted time-space complete counts are 11/20 and 10/20 under the declared 0.15 tolerances, but become 9/20 and 1/20 under 0.05. The archive therefore supports an excitation-dependent identifiability statement and retains the observed bias and selection failures.
