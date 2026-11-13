#!/usr/bin/env python3
"""Rebuild the three FADE smoothing input caches from the verified upstream field.

Install requirements-denoising.txt and run scripts/fetch_benchmark_data.py first.
The archived fits and scores can be read without restoring these input caches.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.fetch_benchmark_data import BENCHMARKS, verify
from fpde_datasets import add_multiplicative_uniform_noise, load_paper_fade
from reproduce.revision_smoothing import ARMS, smooth_observation
from reproduce.revision_smoothing_confirmation import SEEDS, prepare_inputs

REPRODUCE = ROOT / "reproduce"
DIGESTS = REPRODUCE / "FADE_INPUT_SHA256SUMS.txt"


def build_inputs(data, staging: Path) -> None:
    sweep = staging / "revision_smoothing_matched" / "inputs"
    sweep.mkdir(parents=True)
    for seed in range(5):
        observed = add_multiplicative_uniform_noise(data.U, 10.0, seed)
        for arm in ARMS:
            filtered, _ = smooth_observation(observed, arm)
            np.savez_compressed(sweep / f"{arm}_seed{seed}.npz", clean=data.U,
                                observed=observed, denoised=filtered, t=data.t, x=data.x)

    confirmation = staging / "revision_smoothing_confirmation" / "inputs"
    followup = staging / "revision_weak_nlm_followup" / "inputs"
    followup.mkdir(parents=True)
    for seed in SEEDS:
        arrays, _, name = prepare_inputs(data, seed, confirmation)
        filtered, _ = smooth_observation(arrays["observed"], "nlm")
        np.savez_compressed(followup / name, observed=arrays["observed"],
                            t=data.t, x=data.x, weak_nlm_input=filtered)


def verify_cache(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(
            f"SHA-256 mismatch: {path}. Exact reconstruction was tested with "
            "NumPy 2.3.5, SciPy 1.17.0 and scikit-image 0.25.2."
        )


def restore(field: Path, output: Path) -> int:
    expected = {}
    for line in DIGESTS.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        expected[Path(name)] = digest
    missing = []
    for name, digest in expected.items():
        if (output / name).exists():
            verify_cache(output / name, digest)
        else:
            missing.append(name)
    if missing:
        verify(field.read_bytes(), *BENCHMARKS["tsfade_fft.dat"])
        data = load_paper_fade(field)
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output, prefix=".restore-fade-") as tmp:
            staging = Path(tmp)
            build_inputs(data, staging)
            for name, digest in expected.items():
                verify_cache(staging / name, digest)
            for name in missing:
                destination = output / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(staging / name, destination)
                except FileExistsError:
                    verify_cache(destination, expected[name])
    return len(expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field", type=Path, default=ROOT / "data/tsfade_fft.dat",
                        help="verified upstream FADE file")
    parser.add_argument("--output-dir", type=Path, default=REPRODUCE / "reference_results",
                        help="parent of the three smoothing experiment directories")
    args = parser.parse_args()
    try:
        count = restore(args.field, args.output_dir)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"FADE input restoration failed: {exc}\n")
    print(f"Verified all {count} FADE input files in {args.output_dir}")


if __name__ == "__main__":
    main()
