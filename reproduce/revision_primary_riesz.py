"""Reproduce the primary Riesz tables with independent measurement noise.

Run from the supplement root with PYTHONPATH=. and one BLAS thread::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
        python reproduce/revision_primary_riesz.py --workers 2

The 220-model cohort comprises five clean replicates at both horizons and
twenty replicates at 2%, 5% and 10% noise in the short window and at 5% and
10% in the long window, for each Riesz system. Existing compatible reference
fits may be reused explicitly; their original bytes and hashes are preserved.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import scipy

from reproduce._revision_io import (
    OUTPUT_ROOT, REFERENCE_ROOT, check_environment, check_values,
    output_directory, write_json,
)
from reproduce.revision_independent_noise import MEASUREMENT_NAMESPACE, measurement_seed
from reproduce.revision_riesz import SYSTEMS, field_hash, fit_path, load_fit, record_bank, run_one, settings, summarize
from fpde_datasets import add_multiplicative_uniform_noise


def cohort_jobs(out, seeds=range(20), systems=tuple(SYSTEMS)):
    return [(system, factor, noise, seed, out, "riesz")
            for seed in seeds for system in systems for factor in (1, 4)
            for noise in ((0, 2, 5, 10) if factor == 1 else (0, 5, 10))
            if noise or seed < 5]


def fit_primary(job):
    # Clean reference fits have no measurement seed because no noise is drawn.
    # Keep that original metadata rather than retroactively assigning a stream.
    t0 = time.perf_counter()
    run_one(job, measurement_seed=measurement_seed(job[3]) if job[2] else None)
    return dict(file=fit_path(job).name, elapsed_seconds=time.perf_counter()-t0)


def reuse_verified(jobs):
    reused = []
    for job in jobs:
        source = (REFERENCE_ROOT / ("revision_independent_noise" if job[2] == 5 else "revision_riesz")
                  / "runs" / fit_path(job).name)
        if job[2] not in (0, 5) or not source.is_file():
            continue
        target = fit_path(job)
        payload = source.read_bytes()
        if target.exists() and target.read_bytes() != payload:
            raise ValueError(f"A different fit already occupies {target}")
        if not target.exists():
            shutil.copyfile(source, target)
        record = load_fit(job)
        expected_seed = measurement_seed(job[3]) if job[2] else None
        if record.get("measurement_seed") != expected_seed:
            raise ValueError(f"Incorrect archived measurement stream in {source}")
        data, cfg, truth, counts, widths = settings(job[0], job[1], job[2], job[3])
        expected = dict(grid=list(data.U.shape), horizon=float(data.t[-1]), tests=list(counts), widths=list(widths))
        if any(record[key] != value for key, value in expected.items()):
            raise ValueError(f"Incorrect archived configuration in {source}")
        current_clean = field_hash(data.U)
        current_noisy = field_hash(add_multiplicative_uniform_noise(data.U, job[2],
                                  job[3] if expected_seed is None else expected_seed))
        reused.append(dict(file=target.name, source=str(source.relative_to(REFERENCE_ROOT)),
                           sha256=hashlib.sha256(payload).hexdigest(),
                           regenerated_clean_sha256=current_clean, regenerated_noisy_sha256=current_noisy,
                           bitwise_field_match=(current_clean == record["clean_sha256"]
                                               and current_noisy == record["noisy_sha256"])))
    return reused


def run_family(args):
    """Paired full-search family misspecification on the primary noisy fields."""
    if 'space' not in args.systems or not any(seed < 5 for seed in args.seeds):
        return
    out = args.out / "wrong_family"
    with output_directory(out):
        (out / "runs").mkdir(exist_ok=True)
        environment=dict(schema_version=1,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                         measurement_namespace=MEASUREMENT_NAMESPACE,engine='original explicit weak rows',
                         spatial_family='spectral_directional',horizon_factor=4,DE_popsize=7,DE_maxiter=24)
        check_environment(out/'environment.json',environment,any((out/'runs').glob('*.json')))
        jobs = [("space",4,noise,seed,out,"spectral_directional")
                for noise in (0,5,10) for seed in args.seeds if seed<5]
        reused=[]
        for job in jobs:
            source=REFERENCE_ROOT/'revision_riesz'/'wrong_family'/'runs'/fit_path(job).name
            if job[2] or not args.reuse_reference or not source.exists():
                continue
            target=fit_path(job)
            if target.exists() and target.read_bytes()!=source.read_bytes():
                raise ValueError(f"Different clean family fit already occupies {target}")
            shutil.copyfile(source,target)
            load_fit(job)
            reused.append(dict(file=target.name,source=str(source.relative_to(REFERENCE_ROOT)),
                               sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        write_json(out/'reused_reference_provenance.json',reused)
        reused_names={row['file'] for row in reused}
        for job in jobs:
            if fit_path(job).exists() and fit_path(job).name not in reused_names:
                fit_primary(job)
        with ProcessPoolExecutor(args.workers) as pool:
            timing=list(pool.map(fit_primary,[job for job in jobs if not fit_path(job).exists()]))
        write_json(out/'run_timing.json',timing)
        summarize(out,jobs)
        pairs=[]
        for job in jobs:
            correct=load_fit((job[0],job[1],job[2],job[3],args.out,'riesz'))
            alternate=load_fit(job)
            for key in ('measurement_seed','grid','tests','widths'):
                if correct.get(key)!=alternate.get(key):
                    raise ValueError(f"Family pair differs in {key}: {fit_path(job)}")
            _,primary_validation=record_bank(correct,allow_platform_roundoff=True)
            _,alternate_validation=record_bank(alternate,allow_platform_roundoff=True)
            pairs.append(dict(file=fit_path(job).name,measurement_seed=alternate.get('measurement_seed'),
                              primary_clean_sha256=correct['clean_sha256'],primary_noisy_sha256=correct['noisy_sha256'],
                              alternate_clean_sha256=alternate['clean_sha256'],alternate_noisy_sha256=alternate['noisy_sha256'],
                              bitwise_field_match=correct['noisy_sha256']==alternate['noisy_sha256'],
                              primary_validation=primary_validation,alternate_validation=alternate_validation))
        write_json(out/'family_pair_provenance.json',pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT / "primary_riesz")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    parser.add_argument("--systems", choices=tuple(SYSTEMS), nargs="+", default=list(SYSTEMS))
    parser.add_argument("--reuse-reference", action="store_true",
                        help="Reuse and validate the archived clean and independent 5%% fits")
    parser.add_argument("--stage",choices=("all","primary","family"),default="all")
    args = parser.parse_args()
    check_values(parser, args, "seeds", "systems")
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage == 'family':
        run_family(args)
        return
    with output_directory(args.out):
        (args.out / "runs").mkdir(exist_ok=True)
        environment = dict(schema_version=1, python=platform.python_version(),
                           numpy=np.__version__, scipy=scipy.__version__,
                           measurement_namespace=MEASUREMENT_NAMESPACE,
                           clean_protocol="original clean reference without measurement noise",
                           noisy_protocol="independent measurement stream from SeedSequence",
                           engine="original explicit weak rows", horizon_factors=[1, 4],
                           DE_popsize=7, DE_maxiter=24)
        check_environment(args.out / "environment.json", environment,
                          any((args.out / "runs").glob("*.json")))
        jobs = cohort_jobs(args.out, args.seeds, args.systems)
        reused = []
        if args.reuse_reference:
            reused = reuse_verified(jobs)
            write_json(args.out / "reused_reference_provenance.json", reused)
        # Archived byte hashes remain authoritative. Different CPU/libm builds
        # may regenerate slightly different floating-point fields despite equal
        # version numbers; such a hash difference is recorded, never relabelled.
        reused_names = {row['file'] for row in reused}
        for job in jobs:
            if fit_path(job).exists() and fit_path(job).name not in reused_names:
                fit_primary(job)
        pending = [job for job in jobs if not fit_path(job).exists()]
        with ProcessPoolExecutor(args.workers) as pool:
            timing = list(pool.map(fit_primary, pending))
        write_json(args.out / "run_timing.json", timing)
        summarize(args.out, jobs)
        print(json.dumps(dict(n_fits=len(jobs), output=str(args.out)), indent=2))
    if args.stage == 'all':
        run_family(args)


if __name__ == "__main__":
    main()
