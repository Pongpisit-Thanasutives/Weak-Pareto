#!/usr/bin/env bash
#
# run_all.sh -- rerun the original one-dimensional benchmark tables, Figures 2--4
# and related sensitivity, forward-simulation and ablation checks.
# See reproduce/README.md for the revision experiments, graphical overview,
# two-dimensional study, frozen-soil fits and adapted Yu comparison.
#
# The full-budget profile uses seeds 0..4, a differential-evolution population
# multiplier of 7 and 24 generations. The main noise sweep uses 0/1/5/10/20%.
#
# Usage:
#   bash reproduce/run_all.sh [--fast | --smoke] [-j N | --jobs N | --jobs=N]
#                             [--figdir DIR] [--outdir DIR]
#
#     (no flags)     original publication settings
#     -j, --jobs N   parallel workers (default 2 or FPDE_REPRO_JOBS)
#     --figdir DIR   figure output directory (default results/figures)
#     --outdir DIR   table and diagnostic output directory (default results)
#     --fast         reduced computational budget
#     --smoke        test suite and a small Burgers discovery run
#     -h, --help     show this help
#
# Paths are relative to the repository root. The wrapper resolves that root
# and adds it to PYTHONPATH; FRACTIONAL_PARETO_DIR overrides the import path.
#
set -euo pipefail

usage() { sed -n '3,/^set -euo pipefail$/{ /^set -euo pipefail$/!p; }' "${BASH_SOURCE[0]}" | sed 's/^#\{0,1\} \{0,1\}//'; }

# Resolve the directory of this script and the repository root (its parent).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

FIGDIR="results/figures"
OUTDIR="results"
JOBS="${FPDE_REPRO_JOBS:-2}"
FAST=0
SMOKE=0
MODE="publication budget (5 seeds, DE 7x24, noise 0/1/5/10/20%)"

missing_value() {
  echo "error: $1 requires a value." >&2
  usage >&2
  exit 2
}

validate_jobs() {
  case "$JOBS" in
    ''|*[!0-9]*)
      echo "error: --jobs must be a positive integer; received '$JOBS'." >&2
      exit 2
      ;;
  esac
  if [ "$JOBS" -lt 1 ]; then
    echo "error: --jobs must be at least 1; received '$JOBS'." >&2
    exit 2
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --fast)
      FAST=1
      MODE="fast budget (reduced seeds/iterations)"
      shift
      ;;
    --smoke)
      FAST=1
      SMOKE=1
      MODE="smoke test (fast, Burgers only)"
      shift
      ;;
    -j|--jobs)
      [ $# -ge 2 ] || missing_value "$1"
      JOBS="$2"
      shift 2
      ;;
    --jobs=*)
      JOBS="${1#*=}"
      shift
      ;;
    --figdir)
      [ $# -ge 2 ] || missing_value "$1"
      FIGDIR="$2"
      shift 2
      ;;
    --outdir)
      [ $# -ge 2 ] || missing_value "$1"
      OUTDIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done
validate_jobs

# Package directory for imports: explicit override, else the repository root.
PKG_ROOT="${FRACTIONAL_PARETO_DIR:-$REPO_ROOT}"
export PYTHONPATH="${PKG_ROOT}:${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
# Parallelise independent runs, not BLAS internals. This avoids severe CPU
# oversubscription on laptops when two or more discovery workers are active.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
cd "${REPO_ROOT}"

echo "=================================================================="
echo " fractional_pareto -- original one-dimensional benchmarks"
echo "   package root : ${PKG_ROOT}"
echo "   budget       : ${MODE}"
echo "   workers      : ${JOBS}"
echo "   tables  ->     ${OUTDIR}"
echo "   figures ->     ${FIGDIR}"
echo "=================================================================="

# --- dependency checks -------------------------------------------------------
command -v python3 >/dev/null 2>&1 || { echo "error: python3 not found." >&2; exit 1; }
if ! python3 -c "import dataset_configs" >/dev/null 2>&1; then
  echo "error: cannot import the fractional_pareto package." >&2
  echo "       Run this from the package root, or set FRACTIONAL_PARETO_DIR" >&2
  echo "       to the directory that contains dataset_configs.py." >&2
  exit 1
fi
python3 -c "import matplotlib" >/dev/null 2>&1 || {
  echo "warning: matplotlib is not installed; the figure step will fail." >&2
  echo "         install it first, e.g.  pip install matplotlib" >&2
}

mkdir -p "${OUTDIR}" "${FIGDIR}"
export FPDE_REPRO_CACHE="${FPDE_REPRO_CACHE:-${OUTDIR}/.discovery_cache}"
export FPDE_REPRO_JOBS="${JOBS}"

if [ "${SMOKE}" -eq 1 ]; then
  echo
  echo ">>> [smoke 1/2] Running the test suite ..."
  python3 -u -m pytest -q
  echo
  echo ">>> [smoke 2/2] Running tiny Burgers weak/strong discovery ..."
  python3 -u "${SCRIPT_DIR}/smoke_burgers.py" --outdir "${OUTDIR}" --figdir "${FIGDIR}"
  echo
  echo ">>> Smoke mode: skipping publication-scale stages:"
  echo "    - shared campaign precomputation"
  echo "    - publication table and figure generation"
  echo "    - weak-row (K) sensitivity"
  echo "    - forward-model validation"
  echo "    - representative-equation generation"
  echo "    - component ablation"
  echo "    - local spatial-order identifiability and elbow-margin diagnostics"
  echo
  echo "Smoke workflow completed successfully (tests + tiny Burgers weak/strong discovery)."
  exit 0
fi

# Build each command from a nonempty array. This is portable to the older Bash
# versions whose `set -u` handling treats an empty `${array[@]}` expansion as an
# unbound variable (the cause of the former BUDGET_ARGS[@] failure).

# --- 0/9: shared run cache ---------------------------------------------------
echo
echo ">>> [0/9] Precomputing shared discovery runs (jobs=${JOBS}, resumable cache) ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/precompute_campaign.py")
[ "${FAST}" -eq 0 ] || cmd+=(--fast)
cmd+=(--jobs "${JOBS}")
"${cmd[@]}"
echo ">>> shared precompute finished in ${SECONDS}s"

# --- 1/9: tables -------------------------------------------------------------
echo
echo ">>> [1/9] Generating tables from the shared cache ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/make_tables.py")
[ "${FAST}" -eq 0 ] || cmd+=(--fast)
cmd+=(--outdir "${OUTDIR}")
"${cmd[@]}"
echo ">>> tables finished in ${SECONDS}s"

# --- 2/9: figures (Figures 2-4) ---------------------------------------------
echo
echo ">>> [2/9] Generating figures ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/make_figures.py")
[ "${FAST}" -eq 0 ] || cmd+=(--fast)
cmd+=(--figdir "${FIGDIR}")
"${cmd[@]}"
echo ">>> figures finished in ${SECONDS}s"

# --- 3/9: weak-row (K) sensitivity + conditioning --------------
echo
echo ">>> [3/9] Weak-row sensitivity (tab:ksens) ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/make_ksens.py")
[ "${FAST}" -eq 0 ] || cmd+=(--fast)
cmd+=(--jobs "${JOBS}" --outdir "${OUTDIR}")
"${cmd[@]}"
echo ">>> K-sensitivity finished in ${SECONDS}s"

# --- 4/9: forward-model validation -----------------------------
echo
echo ">>> [4/9] Forward-model validation (tab:forward) ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/make_forward.py")
[ "${FAST}" -eq 0 ] || cmd+=(--fast)
cmd+=(--outdir "${OUTDIR}")
"${cmd[@]}"
echo ">>> forward validation finished in ${SECONDS}s"

# --- 5/9: representative discovered equations -----------------
echo
echo ">>> [5/9] Representative discovered equations (tab:equations) ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/make_equations.py")
[ "${FAST}" -eq 0 ] || cmd+=(--fast)
cmd+=(--outdir "${OUTDIR}")
"${cmd[@]}"
echo ">>> discovered equations finished in ${SECONDS}s"

# --- 6/9: component ablation on FADE ----------------------------------------
echo
echo ">>> [6/9] Component ablation on FADE (weak library / continuous orders / polishing) ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/make_ablation.py")
[ "${FAST}" -eq 0 ] || cmd+=(--fast)
cmd+=(--outdir "${OUTDIR}")
"${cmd[@]}"
echo ">>> ablation finished in ${SECONDS}s"


# --- 7/9: support-conditioned local spatial-order identifiability -------------
echo
echo ">>> [7/9] Support-conditioned local spatial-order identifiability ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/run_local_order_identifiability.py" --out "${OUTDIR}/order_identifiability")
[ "${FAST}" -eq 0 ] || cmd+=(--fast)
"${cmd[@]}"
echo ">>> local order-identifiability diagnostic finished in ${SECONDS}s"

# --- 8/9: two-point elbow-margin sensitivity ---------------------------------
echo
echo ">>> [8/9] Two-point elbow-margin sensitivity ..."
SECONDS=0
cmd=(python3 -u "${SCRIPT_DIR}/run_elbow_margin_sensitivity.py" --out "${OUTDIR}/elbow_margin_sensitivity" --jobs "${JOBS}")
if [ "${FAST}" -eq 0 ]; then
  cmd+=(--all-noise --verify-full-rd-space)
else
  cmd+=(--fast)
fi
"${cmd[@]}"
echo ">>> elbow-margin sensitivity finished in ${SECONDS}s"

# --- summary -----------------------------------------------------------------
echo
echo "=================================================================="
echo " All done."
echo " Tables (CSV data + .tex rows to paste into main.tex):"
ls -1 "${OUTDIR}"/table_*.csv "${OUTDIR}"/table_*.tex 2>/dev/null | sed 's/^/   /' || true
echo " Figures:"
ls -1 "${FIGDIR}"/*.png 2>/dev/null | sed 's/^/   /' || true
echo
echo " See reproduce/README.md for the revision experiments and the figure workflows."
echo "=================================================================="
