"""Repeat the paired 5% Riesz fits with a separate measurement-noise stream.

This is the original 80-fit control. revision_primary_riesz.py extends the same
measurement-seed namespace to all primary noisy Riesz table conditions.

From the supplement root:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
        python reproduce/revision_independent_noise.py --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import platform

import numpy as np
import scipy

from fpde_datasets import add_multiplicative_uniform_noise
from reproduce._revision_io import OUTPUT_ROOT, check_environment, check_values, output_directory
from reproduce.revision_riesz import SYSTEMS, field_hash, load_fit, run_one, settings, summarize

# SeedSequence mixes this namespace with the run seed. The initial condition,
# split and optimiser retain the original run seed. Only the noise stream moves.
MEASUREMENT_NAMESPACE = 20261103
NOISE_PERCENT = 5


def measurement_seed(seed):
    seq = np.random.SeedSequence([seed, MEASUREMENT_NAMESPACE])
    return int(seq.generate_state(1, dtype=np.uint64)[0])


def fit_pair(task):
    system, seed, out = task
    separate_seed = measurement_seed(seed)
    jobs = [(system, factor, NOISE_PERCENT, seed, out, "riesz") for factor in (1, 4)]
    short_observations = None
    for job in jobs:
        data = settings(system, job[1], NOISE_PERCENT, seed)[0]
        observed = add_multiplicative_uniform_noise(data.U, NOISE_PERCENT, separate_seed)
        if short_observations is None:
            short_observations = observed
        else:
            # The measurement multipliers must coincide; the clean short prefix
            # already has a discretisation-level agreement check in settings().
            np.testing.assert_allclose(observed[:len(short_observations)], short_observations,
                                       rtol=1e-13, atol=1e-13)
        run_one(job, measurement_seed=separate_seed)
        record = load_fit(job)
        if record.get("measurement_seed") != separate_seed or record["noisy_sha256"] != field_hash(observed):
            raise ValueError(f"Incorrect measurement stream in {system}, horizon {job[1]}, seed {seed}")
    return jobs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT_ROOT / "independent_noise")
    cli.add_argument("--systems", choices=list(SYSTEMS), nargs="+", default=["time_space", "space"])
    cli.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    check_values(cli, args, "systems", "seeds")
    if args.workers < 1:
        cli.error("workers must be positive")
    with output_directory(args.out):
        (args.out / "runs").mkdir(exist_ok=True)
        environment = dict(schema_version=1, python=platform.python_version(), numpy=np.__version__,
                           scipy=scipy.__version__, noise_percent=NOISE_PERCENT,
                           measurement_namespace=MEASUREMENT_NAMESPACE, engine="original explicit weak rows",
                           horizon_factors=[1, 4], DE_popsize=7, DE_maxiter=24)
        check_environment(args.out / "environment.json", environment,
                          any((args.out / "runs").glob("*.json")))
        tasks = [(system, seed, args.out) for system in args.systems for seed in args.seeds]
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [job for pair in pool.map(fit_pair, tasks) for job in pair]
        summarize(args.out, jobs)


if __name__ == "__main__":
    main()
