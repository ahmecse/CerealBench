"""Subsample stability for all five configurations.

We draw 100 subsamples of 61 cereals (80% of the 77 rows) without replacement,
fit every method on each subsample with a fixed seed, and compare:
  1. pairwise ARI between independently perturbed subsamples on their shared
     in-bag rows (membership reproducibility); and
  2. ARI between each subsample fit and the full-data seed-0 partition,
     restricted to the in-bag rows (fidelity to the full-data solution).

For stochastic methods the fixed seed controls initialization inside each
subsample, so these estimands target data perturbation rather than seed noise.
"""

from __future__ import annotations

import argparse
import json

from _common import RESULTS, configure_faiss_threads, read_json, write_json

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from cerealbench.data import prepare_data
from cerealbench.methods import K, MAIN_METHODS, STOCHASTIC_METHODS, fit_all

N_DEFAULT = 100
FRACTION = 0.8
BASE_SEED = 2026
BOOTSTRAP_REPS = 2000


def bootstrap_mean_ci(values: np.ndarray, *, seed: int = 7, reps: int = BOOTSTRAP_REPS) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    indices = rng.integers(0, n, size=(reps, n))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsamples", type=int, default=N_DEFAULT)
    parser.add_argument("--fraction", type=float, default=FRACTION)
    parser.add_argument("--seed", type=int, default=BASE_SEED)
    args = parser.parse_args()

    configure_faiss_threads()
    data = prepare_data("median")
    X = data.X
    n = len(X)
    n_sub = int(round(args.fraction * n))
    rng = np.random.RandomState(args.seed)
    subsets = [np.sort(rng.choice(n, size=n_sub, replace=False)) for _ in range(args.subsamples)]

    reference = np.load(RESULTS / "main_labels_median.npz")
    full_labels = {m: reference[f"{m}__seed0"] for m in MAIN_METHODS}

    # labels_by_method[m][r] aligns with subsets[r] (ascending row positions).
    labels_by_method = {m: [] for m in MAIN_METHODS}
    rows = []
    for rep, idx in enumerate(subsets):
        X_sub = X[idx]
        fits = fit_all(X_sub, seed=0, methods=MAIN_METHODS, k=K)
        for method in MAIN_METHODS:
            y = fits[method].labels
            labels_by_method[method].append(y)
            ari_full = adjusted_rand_score(full_labels[method][idx], y)
            rows.append(
                {
                    "rep": rep,
                    "method": method,
                    "n": n_sub,
                    "n_nonempty": int(len(np.unique(y))),
                    "ari_to_full": float(ari_full),
                }
            )
        if (rep + 1) % 20 == 0:
            print(f"subsample {rep + 1}/{args.subsamples}", flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "subsample_metrics.csv", index=False)

    # Save labels and in-bag indices for independent re-analysis.
    store = {"indices": np.asarray(subsets, dtype=np.int16)}
    for method in MAIN_METHODS:
        store[f"{method}__labels"] = np.asarray(labels_by_method[method], dtype=np.int16)
    np.savez_compressed(RESULTS / "subsample_labels.npz", **store)

    summary_rows = []
    ari_matrices = {}
    for method in MAIN_METHODS:
        ys = labels_by_method[method]
        ari_mat = np.eye(args.subsamples, dtype=np.float64)
        for a in range(args.subsamples):
            for b in range(a + 1, args.subsamples):
                common = np.intersect1d(subsets[a], subsets[b], assume_unique=True)
                mask_a = np.isin(subsets[a], common)
                mask_b = np.isin(subsets[b], common)
                value = adjusted_rand_score(ys[a][mask_a], ys[b][mask_b])
                ari_mat[a, b] = ari_mat[b, a] = value
        ari_matrices[method] = ari_mat
        iu = np.triu_indices(args.subsamples, k=1)
        pairwise = ari_mat[iu]
        # Bootstrap resample subsamples, then recompute mean over ordered pairs.
        brng = np.random.default_rng(11)
        boot = np.empty(BOOTSTRAP_REPS)
        for j in range(BOOTSTRAP_REPS):
            take = brng.integers(0, args.subsamples, size=args.subsamples)
            sub = ari_mat[np.ix_(take, take)]
            boot[j] = (sub.sum() - np.trace(sub)) / (args.subsamples * (args.subsamples - 1))
        full_vals = metrics.loc[metrics.method == method, "ari_to_full"].to_numpy()
        full_lo, full_hi = bootstrap_mean_ci(full_vals)
        summary_rows.append(
            {
                "method": method,
                "n_subsamples": args.subsamples,
                "n_sub": n_sub,
                "mean_pairwise_ari": float(pairwise.mean()),
                "sd_pairwise_ari": float(pairwise.std(ddof=1)),
                "pairwise_ci_low": float(np.quantile(boot, 0.025)),
                "pairwise_ci_high": float(np.quantile(boot, 0.975)),
                "mean_ari_to_full": float(full_vals.mean()),
                "sd_ari_to_full": float(full_vals.std(ddof=1)),
                "full_ci_low": full_lo,
                "full_ci_high": full_hi,
                "min_ari_to_full": float(full_vals.min()),
                "mean_nonempty": float(metrics.loc[metrics.method == method, "n_nonempty"].mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "subsample_stability.csv", index=False)
    np.savez_compressed(RESULTS / "subsample_ari_matrices.npz", **ari_matrices)
    write_json(
        RESULTS / "subsample_manifest.json",
        {
            "experiment": "subsample_stability",
            "subsamples": args.subsamples,
            "fraction": args.fraction,
            "n_sub": n_sub,
            "subset_seed": args.seed,
            "fit_seed": 0,
            "fixed_init_within_subsamples": True,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "methods": list(MAIN_METHODS),
            "stochastic_methods": list(STOCHASTIC_METHODS),
            "k": K,
        },
    )
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
