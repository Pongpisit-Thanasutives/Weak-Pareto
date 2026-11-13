#!/usr/bin/env python3
"""Fetch and verify the small external fields used in the Weak-Pareto study."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "61179b6836ba5483177d3735c4cccc3a8ebb036b"
SOURCE = f"https://raw.githubusercontent.com/yxn1019/FDE_discovery/{COMMIT}/dataset"
BENCHMARKS = {
    "Convection_diffusion.dat": (288300, "6d5df04b8be746cf703865e8b444fbd8d61338e0f4f8e6ce00509cd199c0777e"),
    "tsfade_fft.dat": (288300, "cdec8fadbad94fad798b9e106e97f6846d181495f34e6126a45e2fb542d34dc4"),
}
FROZEN_SOIL = {
    "creep.mat": (960, "15f8d1a8b8f4eeb1736b2f7ff5976b93bed022971183b5f9de992bcb31033fff"),
    "silt.mat": (756, "63d556ec162231c3e4a57552e57ff300843a3d490f2e8561da2744152596f01d"),
}


def verify(payload: bytes, size: int, expected: str) -> None:
    """Require the published byte count and SHA-256 digest."""
    actual = hashlib.sha256(payload).hexdigest()
    if len(payload) != size or actual != expected:
        raise ValueError(f"expected {size} bytes and SHA-256 {expected}; "
                         f"got {len(payload)} bytes and {actual}")


def acquire(path: Path, size: int, expected: str, *, check_only: bool) -> None:
    """Verify a local field or download it without overwriting an existing file."""
    if path.exists() or check_only:
        with path.open("rb") as source:
            try:
                verify(source.read(size + 1), size, expected)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}. Move the file aside before retrying.") from exc
        return

    url = f"{SOURCE}/{path.name}"
    try:
        with urlopen(url, timeout=30) as response:
            payload = response.read(size + 1)
        verify(payload, size, expected)
    except (OSError, URLError, ValueError) as exc:
        raise ValueError(f"{url}: {exc}") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        temporary.write_bytes(payload)
        try:
            # Install atomically. A concurrent writer's copy must pass the same check.
            os.link(temporary, path)
        except FileExistsError:
            acquire(path, size, expected, check_only=True)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    """Install the ADE and FADE fields and, optionally, the clay and silt records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--with-frozen-soil", action="store_true",
                        help="also fetch the clay and silt measurements")
    parser.add_argument("--frozen-soil-dir", type=Path, default=ROOT / "external_data" / "frozen_soil")
    parser.add_argument("--check-only", action="store_true",
                        help="verify existing files without using the network")
    args = parser.parse_args()
    groups = [(args.data_dir, BENCHMARKS)]
    if args.with_frozen_soil:
        groups.append((args.frozen_soil_dir, FROZEN_SOIL))
    for directory, records in groups:
        for name, (size, expected) in records.items():
            path = directory / name
            try:
                acquire(path, size, expected, check_only=args.check_only)
            except (OSError, ValueError) as exc:
                parser.exit(1, f"Data setup failed: {exc}\n")
            print(f"Verified {path}  {expected}")


if __name__ == "__main__":
    main()
