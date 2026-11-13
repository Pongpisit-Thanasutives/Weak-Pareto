"""Check the published replication units, paired inputs, and frozen prediction fits."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).resolve().parents[1] / "reproduce" / "reference_results"


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_riesz_replication_sizes_and_complete_recovery_counts():
    archive = REFERENCE / "revision_riesz"
    inputs = [json.loads(p.read_text()) for p in (archive / "runs").glob("*.json")]
    assert len(inputs) == 220
    keys = [(r["system"], r["factor"], r["noise"], r["seed"]) for r in inputs]
    assert len(set(keys)) == len(keys)
    assert all(r["engine"] == "explicit" and r["spatial_family"] == "riesz" for r in inputs)
    for summary in csv_rows(archive / "summary.csv"):
        cell = [r for r in inputs if r["system"] == summary["system"]
                and r["factor"] == int(summary["factor"]) and r["noise"] == float(summary["noise"])]
        expected_n = 5 if float(summary["noise"]) == 0 else 20
        assert len(cell) == int(summary["n"]) == expected_n
        for metric in ("support_power_ok", "operator_structure_ok", "alpha_mode_ok"):
            k = sum(r["metrics"][metric] for r in cell)
            assert k == int(summary[metric])
            assert float(summary[metric + "_lo"]) - 1e-12 <= k / expected_n
            assert float(summary[metric + "_hi"]) + 1e-12 >= k / expected_n


def test_calibration_and_test_use_separate_initial_fields_and_one_winner_per_rule():
    archive = REFERENCE / "revision_branches"
    manifest = json.loads((archive / "manifest.json").read_text())
    fields = manifest["modes_amplitude_phase"]
    assert fields["training"] != fields["calibration"] != fields["test"]
    assert fields["test"] != fields["training"]
    rows = csv_rows(archive / "candidates.csv")
    assert len(rows) == 540
    for flag in ("selected_internal", "selected_tie", "selected_common"):
        wins = Counter((r["true_alpha"], r["noise_percent"], r["seed"])
                       for r in rows if r[flag] == "True")
        assert len(wins) == 180 and set(wins.values()) == {1}


def test_external_predictions_use_all_twenty_final_explicit_models():
    archive = REFERENCE / "revision_branches"
    rows = csv_rows(archive / "full_riesz_predictions.csv")
    assert {int(r["seed"]) for r in rows} == set(range(20))
    assert len(rows) == 20
    for row in rows:
        source = REFERENCE / "revision_riesz" / "runs" / row["source"]
        assert hashlib.sha256(source.read_bytes()).hexdigest() == row["fit_file_sha256"]
        assert row["engine"] == json.loads(source.read_text())["engine"] == "explicit"
    errors = [float(r["relative_field_error"]) for r in rows if r["status"] == "ok"]
    summary = json.loads((archive / "full_riesz_prediction_summary.json").read_text())
    assert summary["n_attempted"] == len(rows) and summary["n_finite"] == len(errors)
    assert np.isclose(summary["median_finite"], np.median(errors))


def test_fade_comparators_use_paired_observations():
    root = REFERENCE / "revision_comparators"
    records = [json.loads(line) for line in (root / "per_seed.jsonl").read_text().splitlines()]
    assert len(records) == 110
    for name, n, arms in (("fade10", 5, 6), ("fade20", 20, 2)):
        for seed in range(n):
            rows = [r for r in records if r["experiment"] == name and r["seed"] == seed]
            assert len(rows) == arms
            assert len({(r["method"],r["sigma"]) for r in rows}) == arms
            assert len({r["observed_sha256"] for r in rows}) == 1
