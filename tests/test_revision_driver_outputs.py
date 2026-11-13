"""Regression checks for rerunning a subset without altering published evidence."""
import argparse
import csv
import json
from types import SimpleNamespace

import pytest

from reproduce import _revision_io as io
from reproduce import revision_prediction


def test_archive_cannot_be_used_as_output_even_through_symlink(tmp_path):
    alias = tmp_path / "archive"
    alias.symlink_to(io.REFERENCE_ROOT, target_is_directory=True)
    with pytest.raises(ValueError, match="read-only"), io.output_directory(alias / "revision_riesz"):
        pass


def test_interrupted_or_concurrent_writes_do_not_damage_checkpoint(tmp_path):
    file = tmp_path / "records.jsonl"
    records = {7: {"seed": 7}}
    with io.output_directory(tmp_path):
        io.write_checkpoint(file, records)
        with pytest.raises(RuntimeError, match="Another experiment"), io.output_directory(tmp_path):
            pass
        with pytest.raises(OSError), io.atomic_output(file) as stream:
            stream.write("partial")
            raise OSError("interrupted")
    assert io.read_checkpoint(file, lambda row: row["seed"]) == records
    file.write_text(file.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        io.read_checkpoint(file, lambda row: row["seed"])


@pytest.mark.parametrize("values", [[1, 1], [-1]])
def test_seed_lists_must_be_distinct_and_nonnegative(values):
    with pytest.raises(SystemExit):
        io.check_values(argparse.ArgumentParser(), SimpleNamespace(seeds=values), "seeds")


@pytest.mark.parametrize(("key", "value", "reason"), [
    ("spatial_family", "spectral_directional", "space-Riesz"),
    ("measurement_seed", 12345, "measurement seed"),
])
def test_prediction_rejects_different_fit_protocols(tmp_path, key, value, reason):
    name = "space_x1_n5_s000.json"
    model = json.loads((io.REFERENCE_ROOT / "revision_riesz" / "runs" / name).read_text())
    model[key] = value
    (tmp_path / name).write_text(json.dumps(model))
    with pytest.raises(ValueError, match=reason):
        revision_prediction.run(SimpleNamespace(fits=tmp_path, outdir=tmp_path))


def test_riesz_missing_or_mislabeled_inputs_are_rejected_before_diagnostics(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(io.REFERENCE_ROOT.parent))
    from reproduce import revision_riesz as driver

    job = ("space", 1, 5, 0, tmp_path, "riesz")
    with pytest.raises(FileNotFoundError, match="horizon stage"):
        driver.diagnostics(tmp_path, [0], [job])
    (tmp_path / "runs").mkdir()
    model = json.loads((io.REFERENCE_ROOT / "revision_riesz" / "runs" / driver.fit_path(job).name).read_text())
    model["seed"] = 2
    driver.fit_path(job).write_text(json.dumps(model))
    with pytest.raises(ValueError, match="conflicts"):
        driver.load_fit(job)


def test_selector_force_replaces_archived_rows_and_summary_respects_requested_seeds(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(io.REFERENCE_ROOT.parent))
    from reproduce import revision_selector as driver

    calls = []
    def run_case(dataset, seed, force):
        calls.append((seed, force))
        return [dict(dataset=dataset, seed=seed, margin=m, support_recovery=True,
                     complete_recovery=force, source="full selector" if force else "archived full selector")
                for m in driver.MARGINS]

    monkeypatch.setattr(driver, "run_case", run_case)
    args = SimpleNamespace(datasets=[driver.RD_SPACE], seeds=[0, 1], rerun_space_rd=False, outdir=tmp_path)
    driver.run(args)
    args.seeds = [1]
    args.rerun_space_rd = True
    driver.run(args)
    driver.run(args)
    assert calls == [(0, False), (1, False), (1, True)]
    with (tmp_path / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and all(r["n"] == "1" and r["n_complete"] == "1" for r in rows)
    assert len(io.read_checkpoint(tmp_path / "per_seed.jsonl", driver.row_key)) == 6
