"""Check that a recorded CLI candidate-power override reaches the actual fit."""

import json
from pathlib import Path
import subprocess
import sys


def test_cli_uses_requested_candidate_powers(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_all_methods.py"
    subprocess.run(
        [sys.executable, str(script), "--datasets", "synthetic_space_fractional_RD",
         "--methods", "vanilla_pareto", "--noise-levels", "0", "--seeds", "0",
         "--p-values", "2", "--cmax", "1", "--maxiter", "0", "--popsize", "2",
         "--output-dir", str(tmp_path), "--quiet"],
        check=True, capture_output=True, text=True,
    )
    (tracking_path,) = tmp_path.rglob("run_tracking.json")
    tracking = json.loads(tracking_path.read_text())
    assert tracking["status"] == "ok"
    assert tracking["config_search_space"]["p_values"] == [2]
    assert [power for power, _ in tracking["selected"]["terms"]] == [2]
