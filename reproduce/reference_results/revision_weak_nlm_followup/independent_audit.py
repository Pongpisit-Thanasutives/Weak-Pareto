"""Recompute follow-up statistics, pairing and representative exact ridge fits.

Run from the project root in a fresh process with the declared dependencies.
This verifier uses the stored inputs and numerical feature builder; the metric
and interval calculations below do not call the experiment's aggregation code.
"""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from reproduce import revision_weak_nlm_followup as driver
import numpy as np
from scipy.stats import norm, t


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()


def metrics(model):
    assert model["c"] == len(model["p_tuple"]) == len(model["beta_tuple"]) == len(model["coefficients"])
    support = len(model["p_tuple"]) == 2 and sorted(model["p_tuple"]) == [0, 0]
    branch = model["alpha_mode"] == "fractional_subunit"
    ea = abs(model["alpha"] - .8)
    if not support:
        return dict(support_power_ok=False, alpha_mode_ok=branch, operator_structure_ok=False)
    remaining = [0, 1]
    betas, coeffs = [], []
    for beta, coefficient in [(1., -1.), (1.7, .5)]:
        index = min(remaining, key=lambda i: abs(model["beta_tuple"][i] - beta))
        remaining.remove(index)
        betas.append(abs(model["beta_tuple"][index] - beta))
        coeffs.append(abs(model["coefficients"][index] - coefficient))
    return dict(support_power_ok=True, alpha_mode_ok=branch,
        operator_structure_ok=branch and ea <= .15 and max(betas) <= .15,
        e_alpha=ea, e_beta_max=max(betas),
        e_xi_max=max(coeffs[0] / (1. + 1e-12), coeffs[1] / (.5 + 1e-12)),
        e_xi_l2=np.linalg.norm(coeffs) / (np.sqrt(1.25) + 1e-12))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


def main():
    rows = load_rows(HERE / "runs.jsonl")
    assert len(rows) == 20 and {r["seed"] for r in rows} == set(range(100, 120))
    parents = {(r["seed"], r["arm"]): r for r in load_rows(driver.PARENT / "runs.jsonl")}
    summary = json.loads((HERE / "aggregate.json").read_text())
    calculated = {}
    for row in rows:
        seed = row["seed"]
        with np.load(HERE / "inputs" / row["input_file"]) as saved:
            with np.load(driver.PARENT / "inputs" / f"seed{seed}.npz") as original:
                for key in ("observed", "t", "x"):
                    np.testing.assert_array_equal(saved[key], original[key])
                assert digest(original["clean"]) == row["clean_sha256"]
            filtered, metadata = driver.smooth_observation(saved["observed"], "nlm")
            np.testing.assert_array_equal(filtered, saved["weak_nlm_input"])
            assert row["preprocessing"] == metadata
            assert digest(saved["observed"]) == row["observed_sha256"]
            assert digest(filtered) == row["input_sha256"]
        for comparator in ("weak_raw", "strong_gaussian4"):
            assert row["observed_sha256"] == parents[(seed, comparator)]["observed_sha256"]
        assert row["summary"]["config"] == parents[(seed, "weak_raw")]["summary"]["config"]
        for key in ("alpha", "alpha_mode", "p_tuple", "beta_tuple", "val_rel_mse", "train_rel_mse"):
            assert row["selection"][key] == row["final"][key]
        calculated[seed] = metrics(row["final"])
        for key, value in calculated[seed].items():
            if isinstance(value, (bool, np.bool_)):
                assert row["final_metrics"][key] == value
            else:
                close(row["final_metrics"][key], value)
    arm = summary["arms"]["weak_nlm"]
    for label, key in [("support", "support_power_ok"), ("branch", "alpha_mode_ok"), ("complete", "operator_structure_ok")]:
        k = sum(m[key] for m in calculated.values())
        assert arm[label]["k"] == k and arm[label]["n"] == 20
        p, z = k / 20, norm.ppf(.975)
        midpoint = (p + z*z/40) / (1 + z*z/20)
        radius = z*np.sqrt(p*(1-p)/20 + z*z/1600) / (1+z*z/20)
        close(arm[label]["wilson95"], [max(0, midpoint-radius), min(1, midpoint+radius)])
    qualified = [s for s in sorted(calculated) if calculated[s]["support_power_ok"]]
    assert arm["qualifying_seeds"] == qualified
    for key in ("e_alpha", "e_beta_max", "e_xi_max", "e_xi_l2"):
        values = np.array([calculated[s][key] for s in qualified])
        close(arm["conditional_errors"][key]["mean"], values.mean())
        close(arm["conditional_errors"][key]["sample_sd"], values.std(ddof=1))
        assert arm["conditional_errors"][key]["n"] == len(qualified)
    for comparator, pair in summary["paired"].items():
        eligible = [s for s in qualified if parents[(s, comparator)]["final_metrics"]["support_power_ok"]]
        assert pair["qualifying_seeds"] == eligible
        assert [r["seed"] for r in pair["excluded_pairs"]] == [s for s in sorted(calculated) if s not in eligible]
        differences = np.array([metrics(parents[(s, comparator)]["final"])["e_xi_max"] - calculated[s]["e_xi_max"] for s in eligible])
        estimate = pair["e_xi_max"]
        close(estimate["mean"], differences.mean())
        close(estimate["sample_sd"], differences.std(ddof=1))
        half = t.ppf(.975,len(differences)-1)*differences.std(ddof=1)/np.sqrt(len(differences))
        close(estimate["t95_interval"], [differences.mean()-half, differences.mean()+half])
        assert estimate["df"] == len(differences)-1
    checks = []
    for seed in [100, 103]:
        row = next(r for r in rows if r["seed"] == seed)
        config = driver.DiscoveryConfig(**row["summary"]["config"])
        with np.load(HERE / "inputs" / row["input_file"]) as arrays:
            data = driver.GridDataset(U=arrays["weak_nlm_input"], t=arrays["t"], x=arrays["x"],
                name=row["summary"]["dataset"], truth=row["summary"]["truth"])
        bank = driver.build_weak_candidate_library(data, config, test_budget="paper", verbose=False)
        model = row["final"]
        target = bank.target_exact(model["alpha"], alpha_mode=model["alpha_mode"])
        features = bank.library_exact(model["alpha"], model["p_tuple"], model["beta_tuple"], alpha_mode=model["alpha_mode"])
        valid = np.isfinite(target) & np.all(np.isfinite(features), axis=1)
        X, y = features[valid], target[valid]
        scales = np.linalg.norm(X, axis=0)
        assert np.all(scales > 1e-12)
        normalized = X/scales
        coefficients = np.linalg.solve(normalized.T@normalized+config.ridge*np.eye(X.shape[1]), normalized.T@y)/scales
        close(model["coefficients"], coefficients)
        residual = np.linalg.norm(y-X@coefficients)/(np.linalg.norm(y)+1e-14)
        close(row["final_all_row_exact_rel_l2"], residual)
        assert len(y) == row["final_rows"] == row["selection_rows"]
        checks.append(dict(seed=seed, rows=len(y), exact_ridge_coefficients=coefficients.tolist(), exact_relative_residual=float(residual)))
    report = dict(n_observations=20, n_metrics_independently_recomputed=20,
        all_paired_observations_and_grids_match=True, all_nlm_inputs_reproduced_exactly=True,
        all_filter_metadata_match=True, unchanged_search_configuration=True,
        all_recovery_counts_and_Wilson_intervals_match=True,
        coefficient_error_and_paired_intervals_match=True,
        qualifying_pairs={name:len(value["qualifying_seeds"]) for name,value in summary["paired"].items()},
        independent_exact_refits=checks)
    (HERE / "independent_verification.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
