from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reproduce" / "reference_results" / "elbow_margin_sensitivity"


def _rows(name: str) -> list[dict[str, str]]:
    with (REF / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_manuscript_elbow_margin_table_matches_archive() -> None:
    rows = {
        r["benchmark"]: r
        for r in _rows("summary.csv")
        if abs(float(r["noise_percent"]) - 10.0) < 1e-12
    }
    expected = {
        "FADE": (0.971, 1.124, 5, 5, 5),
        "Fractional Burgers": (2.019, 2.269, 5, 5, 5),
        "Frac. RD (space)": (0.107, 0.267, 5, 3, 1),
        "Frac. RD (time-space)": (0.384, 0.663, 5, 5, 5),
    }
    assert set(rows) == set(expected)
    for name, (lo, hi, n10, n15, n20) in expected.items():
        r = rows[name]
        assert round(float(r["min_delta12"]), 3) == lo
        assert round(float(r["max_delta12"]), 3) == hi
        assert int(r["c2_clears_m0.10"]) == n10
        assert int(r["c2_clears_m0.15"]) == n15
        assert int(r["c2_clears_m0.20"]) == n20


def test_full_rd_space_margin_verification_matches_manuscript() -> None:
    rows = _rows("rd_space_full_selector_summary.csv")
    got = {
        round(float(r["margin"]), 2): (
            int(r["support_power_recovery"]),
            int(r["operator_structure_recovery"]),
            int(r["n"]),
        )
        for r in rows
    }
    assert got == {
        0.10: (5, 0, 5),
        0.15: (3, 0, 5),
        0.20: (1, 0, 5),
    }


def test_all_space_rd_c2_candidates_fail_complete_operator_recovery() -> None:
    rows = _rows("rd_space_c2_candidates_10pct.csv")
    assert len(rows) == 5
    assert all(r["c2_support_power_ok"] == "True" for r in rows)
    assert all(r["c2_operator_structure_ok"] == "False" for r in rows)
