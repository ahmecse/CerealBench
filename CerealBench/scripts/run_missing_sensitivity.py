"""Sensitivity of method quality to the handling of -1 missing-value sentinels.

Each scenario uses a single consistent imputation and scaling pipeline, 30
shared seeds, and the same five configurations as the main benchmark.
"""

from __future__ import annotations

import argparse

from _common import RESULTS, configure_faiss_threads, write_json

import pandas as pd

from cerealbench.data import prepare_data
from cerealbench.methods import K, MAIN_METHODS, fit_all
from cerealbench.metrics import recompute_sse, silhouette_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    args = parser.parse_args()
    configure_faiss_threads()
    rows = []
    metadata = {}
    for impute in ("median", "mean", "complete"):
        data = prepare_data(impute)
        X = data.X
        metadata[impute] = data.to_metadata()
        for seed in range(args.seeds):
            fits = fit_all(X, seed=seed, methods=MAIN_METHODS, k=K)
            for method in MAIN_METHODS:
                y = fits[method].labels
                rows.append(
                    {
                        "impute": impute,
                        "n": int(X.shape[0]),
                        "seed": seed,
                        "method": method,
                        "sse": recompute_sse(X, y),
                        "silhouette": silhouette_score(X, y),
                        "n_nonempty": int(len(set(y.tolist()))),
                    }
                )
        print(f"completed imputation={impute} (n={X.shape[0]}, seeds={args.seeds})", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "missing_sensitivity_runs.csv", index=False)
    write_json(
        RESULTS / "missing_sensitivity_manifest.json",
        {
            "experiment": "missing_value_sensitivity",
            "seeds": args.seeds,
            "methods": list(MAIN_METHODS),
            "k": K,
            "imputation_metadata": metadata,
        },
    )
    summary = (
        frame.groupby(["impute", "method"])[["sse", "silhouette"]]
        .agg(["mean", "std"])
        .round(4)
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
