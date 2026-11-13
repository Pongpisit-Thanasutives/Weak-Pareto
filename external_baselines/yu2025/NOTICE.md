# Source and redistribution notice

The upstream Yu et al. code is **not redistributed** in this archive: the supplied snapshot did not contain a clear redistribution licence. Only the newly written adapter (`yu_baseline.py`), which reimplements the Yu et al. method and records all behavioural changes, is included.

The adapter is self-contained and does not import the upstream implementation. To run the packaged comparison, obtain the shared benchmark fields using `python scripts/fetch_benchmark_data.py`. For an optional source comparison, place a separately obtained copy of the Yu et al. repository under `external_baselines/yu2025/original/`. The campaign manifest compares the benchmark data file with the copy in that directory; it does not compare source code. When that data file is absent, its byte identity is recorded as not verified. Hashes of the clean and noisy fields actually used by the packaged campaign are retained for within-campaign provenance.

Adapter changes relative to the upstream method: deterministic per-seed train/validation splits, prevention of validation leakage in STRidge, a matched optimisation protocol and budget, and a bank-mode fractional-order search; see `yu_baseline.py` and [integration notes](../../docs/YU2025_BASELINE_INTEGRATION.md).

Paper:

X. Yu et al., “A data-driven framework for discovering fractional differential equations in complex systems,” *Nonlinear Dynamics*, 113, 24557–24577 (2025). DOI: 10.1007/s11071-025-11373-z.
