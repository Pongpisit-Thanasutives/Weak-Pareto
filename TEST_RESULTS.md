# Verification of the revised release

## Public repository check, 7 November 2026

The public checkout passed all 236 tests with the real scikit-image NLM backend and the two benchmark fields acquired from their pinned source. The test suite ran with the 75 FADE preprocessing archives excluded. The restoration command subsequently reproduced all 75 archived file hashes in a separate directory. Figures 1–4 rendered identically to the manuscript figures at 96 dpi. The numerical environment used Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and scikit-image 0.25.2.

## Final resubmission audit — 6 November 2026

A repeat audit of the final extracted package passed the full 236-test suite
with no failures or skips and reproduced the documented tutorial. Independent
mathematical and numerical checks found no discrepancy in the reviewed results.
The final edits clarify the Caputo implementation docstring, the ablation-table
source mapping, and the distinction between neural-adapter source provenance and
benchmark-data hashes. No numerical algorithm or archived result changed.

The final release passed **236 tests**, with no failures or skips, using Python
3.12.14, NumPy 2.3.5, SciPy 1.17.0, scikit-image 0.25.2 and pytest 9.2.0.
The suite included the actual NLM backend and used the original ADE/FADE files
retrieved with the packaged SHA-256 verification. One deprecation warning came
from an external pytest plugin. The documented tutorial completed successfully;
all 165 released Python files parsed, all five shell scripts passed syntax checks,
the documentation audit passed, and 73 local documentation links resolved.

The audit corrected the two-dimensional complete-recovery check to require the
true temporal branch explicitly, in addition to support and order tolerances.
Six regression cases cover near-integer branch mistakes. All 95 archived
two-dimensional fits already use the true branch, so no reported result changed.
Other changes correct comments and archive paths and remove an unused test path.
No discovery algorithm, archived numerical result or frozen source snapshot changed.

Independent checks reproduced 1,417 metric evaluations from archived parameters
(including branch candidates and tolerance rescoring, not 1,417 independent runs),
the reported paired coefficient-error intervals, and all 20 new-initial-condition
prediction errors. Operator-matrix, variance, endpoint-weight and spectral-phase
checks agreed with the derivations. These checks do not replace a rerun of every
publication experiment or establish general estimator consistency.

## Earlier verification and experiment provenance

Checked on 4 November 2026. The full suite passed **226 tests** with Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0, including the actual scikit-image 0.25.2 NLM backend. A second environment with NumPy 2.5.4 and SciPy 1.18.1 passed **225 tests**, with the optional NLM-backend test skipped because scikit-image was not installed there. The first environment emitted one third-party pytest-plugin deprecation warning.

Python source files, including archived snapshots, are checked for syntax. All five shell scripts pass `bash -n`. The public documentation audit passes. Tests cover operator identities, branch separation, exact refits, noise pairing, covariance terms, unsupported inputs and independent forward-solver checks; byte compilation alone is not treated as numerical verification.

| Current evidence | Checks actually completed |
|---|---|
| Primary Riesz | 220 primary fits and 15 wrong-family fits; independent measurement streams; paired-prefix and test-geometry checks; refreshed parameter/identity/margin/sensitivity summaries and 20 untouched-field predictions. Reused records retain original hashes, with explicitly recorded numerical reconstruction checks. |
| Two-term Riesz appendix | Ten independent-noise fits, identical observations across default/adjusted settings, no double noise injection, and exact preservation of the unrelated ADE rows. |
| Optional temporal calibration | 220 complete fits and 660 branch finalists, nine controlled settings, calibration/test separation and explicit nonlinear-candidate refusal. Analytical and independently checked modal propagation tests include the difficult complex-argument case. |
| Matched smoothing | 70 fits from 35 paired arrays; 105 input-array hashes, complete selection/refit records and 20 frozen source files verified. All 35 preprocessing arrays remain bitwise unchanged after the isolated backend-reporting fix. |
| Frozen smoothing confirmation | Forty fits on twenty new paired noise realizations, a prospectively frozen width-4/raw comparison, and a paired coefficient-error interval. Protocol, source and input hashes are checked; numerical results and failures are preserved. |
| Raw pointwise follow-up | Twenty more fits on the same archived FADE observations as the two-method confirmation. All twenty input hashes, pointwise configurations, selection scores and exact refits were checked independently. |
| Fixed NLM--Weak follow-up | Twenty fits on the same observations with the earlier fixed NLM configuration. All twenty NLM arrays and metadata reproduce exactly; all recovery/error/interval calculations agree with independent recomputation. Direct normalized ridge solves at exact selected orders match two representative fits, including an incomplete recovery. |
| Excitation | 164 fits; 340 archive hashes; five reports regenerated byte-for-byte. Independent modal-reference convergence and original-generator replication checked. |
| Supplementary selectors | Exhaustive Gram scoring checked against direct enumeration; all 60 stability folds use frozen observations; all 40 family pairs share fitting/calibration arrays; all 80 predictions agree with the final propagator. Five independently rerun Riesz defaults match the primary fits within 1e-10. |
| Two dimensions | All 95 corrected fits recomputed; original input hashes preserved. Branch-safe targets, Gram interpolation, exact integer time, branch-confined polishing and final refits pass 21 focused tests. |

The manuscript, response and supplementary tables were checked against these archives. The PDF build has no undefined references or citations. Mathematical review found no error in the reviewed variance, nonlinear-bias, endpoint-weight, projection or spectral-phase derivations. These checks do not establish estimator consistency or universal identifiability; the reported numerical failures remain part of the results.

The final audit independently recomputed recovery and parameter errors for 1,409 archived model/candidate records, including all forty smoothing-confirmation models and all 95 corrected two-dimensional fits. Candidate records are not independent experimental replicates. Independent operator-matrix, covariance, endpoint-weight and coefficient-projection calculations agreed with the reported derivations. The Yu spline interpolant reproduced its observed grid values to floating-point precision. Final naming and docstring edits preserve the numerical algorithms and archived source snapshots.

Earlier archives and their original checks are retained for provenance. Current result locations and the distinction between primary and historical evidence are documented in [RESULTS_STATUS.md](RESULTS_STATUS.md) and [the paper result guide](docs/PAPER_RESULTS_GUIDE.md).

The historical overview helper now explicitly reads the preserved pre-correction 2D archive; its fixed-value regression check no longer mixes historical figure inputs with the current branch-separated rerun. Figure 1 reads the twenty-seed confirmation, raw pointwise follow-up and corrected 2D results. The standalone graphical abstract is the original conceptual artwork.

The 5 November follow-up used the original confirmation's frozen numerical sources and preserved all 48 files in that archive. The release suite was rerun in the second numerical environment with 225 passes and one optional NLM-backend skip.

On 6 November, the focused NLM follow-up and the existing smoothing/confirmation
tests passed **20 tests**, including four new tests for pairing, failed-support
accounting, frozen-protocol validation and isolated archived-source imports.
NumPy 2.3.5, SciPy 1.17.0 and scikit-image 0.25.2 match the declared experiment.
Two existing tests initially required the external FADE text file; they passed
using a temporary text fixture that roundtrips the archived clean array exactly.
That fixture is not part of the release or the new experiment: all twenty new
fits read the original archived observed arrays directly. Both exploratory
coefficient-error intervals include zero. No earlier numerical archive was
modified, and the original confirmation's primary comparison is unchanged.
