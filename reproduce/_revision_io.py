"""Shared output safeguards for the revision experiment commands."""
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

REFERENCE_ROOT = Path(__file__).resolve().parent / "reference_results"
OUTPUT_ROOT = REFERENCE_ROOT.parents[1] / "results" / "revised"


def check_values(parser, args, *names):
    for name in names:
        values = getattr(args, name)
        if len(values) != len(set(values)):
            parser.error(f"--{name} must contain distinct values")
        if name == "seeds" and min(values) < 0:
            parser.error("--seeds must be nonnegative")


def check_output(path):
    resolved = path.resolve()
    if resolved.is_relative_to(REFERENCE_ROOT):
        raise ValueError(f"The archived references are read-only. Choose another output path: {path}")


@contextmanager
def output_directory(path):
    """Enforce one writer per output directory; locks release on process exit."""
    check_output(path)
    path.mkdir(parents=True, exist_ok=True)
    lock = path / ".revision.lock"
    check_output(lock)
    with lock.open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another experiment is writing to {path}") from exc
        yield


@contextmanager
def atomic_output(path):
    """Replace a file only after its full contents have been written."""
    check_output(path)
    stream = NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                dir=path.parent, prefix="." + path.name, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path, rows, fields=None):
    with atomic_output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data, indent=2):
    with atomic_output(path) as stream:
        json.dump(data, stream, indent=indent, allow_nan=False)
        stream.write("\n")


def read_checkpoint(path, key):
    records = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            identifier = key(row)
            if identifier in records:
                raise ValueError(f"Duplicate record {identifier} in {path}")
            records[identifier] = row
    return records


def write_checkpoint(path, records):
    with atomic_output(path) as stream:
        for key in sorted(records):
            stream.write(json.dumps(records[key], allow_nan=False) + "\n")


def check_environment(path, environment, has_records):
    """Refuse to attribute an existing checkpoint to a different runtime."""
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != json.loads(json.dumps(environment)):
            raise ValueError(f"Environment or protocol differs from {path}. Use a fresh output directory.")
    elif has_records:
        raise ValueError(f"Existing runs have no {path.name}. Use a fresh output directory.")
    else:
        write_json(path, environment)
