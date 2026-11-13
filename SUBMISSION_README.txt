ONLINE RESOURCE 1 — REVISED MANUSCRIPT

Robust data-driven discovery of fractional differential equations via weak
formulations and Pareto-based subset selection
Nonlinear Dynamics
Pongpisit Thanasutives and Yoshinobu Kawahara
Center for Advanced Intelligence Project (AIP), RIKEN, Tokyo, Japan
Graduate School of Information Science and Technology, The University of Osaka,
Suita, Japan
Corresponding author: Pongpisit Thanasutives <pongpisit.thanasutives@riken.jp>

Read README.md for installation and the Python API. The main entry points are:

  docs/PAPER_RESULTS_GUIDE.md    Manuscript label or claim -> script and archive
  reproduce/README.md           Exact reproduction commands, including the revision
  RESULTS_STATUS.md             Original and additional reference records
  external_data/frozen_soil/README.md   Third-party data, hashes and Kelvin fit

Run commands from Supplementary_Code/. Install requirements.txt and run
python scripts/fetch_benchmark_data.py to obtain the verified ADE and FADE fields.
See data/README.md for offline setup. From the code root, render Figure 1 with
python -m reproduce.make_graphical_overview. The output is in results/figures/.
The separate manuscript package supplies the original conceptual graphical abstract.

Current Riesz results use reproduce/reference_results/primary_riesz/: its runs/
directory contains the 220 primary fits on paired horizons with independent
initial-field and measurement-noise streams. The predictions/ directory records
the new-initial-condition test of the 20 short-window space-Riesz fits at 5% noise.
The separate two-term Riesz example is in primary_two_term_riesz/. Historical
campaigns, including revision_riesz/ and revision_branches/, are retained for
provenance and are distinguished from current evidence in RESULTS_STATUS.md.
Use docs/PAPER_RESULTS_GUIDE.md to locate every revised result and a fresh
results/ directory when regenerating fits.

Tutorial: python examples/tutorial_weak_pareto.py
Tests: python -m pytest -q
Documentation check: python scripts/check_documentation.py
Repository: https://github.com/Pongpisit-Thanasutives/Weak-Pareto
