# Fixed NLM preprocessing for Weak-Pareto: subsequent comparison

This archive contains twenty additional fits on exactly the twenty observations
in `../revision_smoothing_confirmation/inputs/`. It does not change the original
raw-weak/Gaussian-pointwise confirmation or its prespecified primary analysis.
The NLM configuration comes unchanged from the earlier five-observation sweep.
Protocol, source and driver were frozen before these fits; no parameter was tuned.

`protocol_frozen.json` gives the timestamp and exact protocol; `manifest.json`
records runtime versions, original input/source hashes and the driver hash.
`source_snapshot/` preserves the numerical implementation and follow-up driver.
`inputs/` contains the original observed arrays and fixed NLM outputs.
`runs.jsonl` contains all twenty fits, selected equations, exact coefficient refits
and per-run metrics. `aggregate.json` contains support/branch/complete recovery,
conditional errors and paired differences against both original comparator arms.
`per_run.csv` is a compact view of those records.

The four incomplete recoveries (seeds103,106,112,117) have correct support and
temporal branch but spatial-order error above0.15. They remain in every relevant
count and coefficient comparison. No support failures or execution failures
occurred. The replication unit is one independently noised field, not a fit;
there are twenty noise realizations of one fixed trajectory.

`verification.json` checks protocol, archive, source, grid and input integrity.
`independent_verification.json` records independently recomputed metrics, recovery
intervals, paired-t intervals, all twenty NLM outputs, and direct normalized ridge
solves for seeds100 and103. Re-run `independent_audit.py` in a fresh Python process
from the project root with the declared dependencies. `SHA256SUMS` covers this
archive except the checksum file itself.

See `../../WEAK_NLM_FOLLOWUP.md` for commands and interpretation.
