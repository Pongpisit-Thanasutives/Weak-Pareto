"""Regression checks for the fixed-horizon, independent measurement-noise control."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from fpde_datasets import add_multiplicative_uniform_noise
from reproduce.revision_independent_noise import measurement_seed
from reproduce.revision_riesz import build_bank, settings


@pytest.mark.parametrize("system", ["space", "time_space"])
def test_separate_stream_changes_only_measurement_noise_and_preserves_prefix(system):
    seed, percent = 3, 5
    separate = measurement_seed(seed)
    observed = []
    for horizon_factor in (1, 4):
        data, cfg, _, counts, widths = settings(system, horizon_factor, percent, seed)
        bank = build_bank(data, cfg, counts, widths, measurement_seed=separate)
        original = build_bank(data, cfg, counts, widths)
        assert bank.config.seed == original.config.seed == seed
        assert original.measurement_seed == seed and bank.measurement_seed == separate
        np.testing.assert_array_equal(bank.U, add_multiplicative_uniform_noise(data.U, percent, separate))
        np.testing.assert_array_equal(original.U, add_multiplicative_uniform_noise(data.U, percent, seed))
        assert not np.array_equal(bank.U, original.U)
        np.testing.assert_array_equal(bank.time_tests, original.time_tests)
        np.testing.assert_array_equal(bank.space_tests, original.space_tests)
        observed.append(bank.U)
    np.testing.assert_array_equal(observed[1][:len(observed[0])], observed[0])


def test_measurement_stream_is_deterministic_and_distinct_for_each_run():
    seeds = [measurement_seed(seed) for seed in range(20)]
    assert len(set(seeds)) == len(seeds)
    assert seeds == [measurement_seed(seed) for seed in range(20)]
    assert not set(seeds).intersection(range(20))


def test_independent_archive_pairs_retain_original_clean_inputs():
    root = Path(__file__).resolve().parents[1] / "reproduce" / "reference_results"
    independent = root / "revision_independent_noise"
    original = root / "revision_riesz"
    with (independent / "summary.csv").open() as fd:
        summary = list(csv.DictReader(fd))
    assert len(summary) == 4
    assert len(list((independent / "runs").glob("*.json"))) == 80
    time_space_errors = {}
    for row in summary:
        records = []
        for seed in range(20):
            name = f"{row['system']}_x{row['factor']}_n5_s{seed:03}.json"
            record = json.loads((independent / "runs" / name).read_text())
            previous = json.loads((original / "runs" / name).read_text())
            for key in ("system", "factor", "seed", "noise", "clean_sha256", "grid", "tests",
                        "widths", "bounds", "engine", "spatial_family"):
                assert record[key] == previous[key]
            assert record["measurement_seed"] == measurement_seed(seed)
            assert record["noisy_sha256"] != previous["noisy_sha256"]
            records.append(record)
        assert int(row["n"]) == len(records)
        for column in ("support_power_ok", "alpha_mode_ok", "operator_structure_ok"):
            assert int(row[column]) == sum(r["metrics"][column] for r in records)
        if row["system"] == "time_space":
            assert int(row["operator_structure_ok"]) == 4
            time_space_errors[int(row["factor"])] = np.array([r["metrics"]["e_beta_max"] for r in records])
    assert np.count_nonzero(time_space_errors[4] < time_space_errors[1]) == 17
    assert time_space_errors[1].mean() == pytest.approx(0.30165, abs=5e-6)
    assert time_space_errors[4].mean() == pytest.approx(0.14493, abs=5e-6)
