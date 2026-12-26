"""Epoch-budget sensitivity for default e-means and CPU o-means.

Thirty shared initializations per budget.  The budget changes the reference
batch/step laws as well as the number of passes, so this is a sensitivity
analysis of the configured methods, not a controlled convergence curve.
"""

from __future__ import annotations

import argparse

from _common import RESULTS, configure_faiss_threads, write_json

import pandas as pd

from cerealbench.data import prepare_data
from cerealbench.methods import K, make_shared_init, fit_method
from cerealbench.metrics import recompute_sse, silhouette_score

BUDGETS = (1, 2, 5, 10, 20)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    args = parser.parse_args()
    configure_faiss_threads()
    X = prepare_data("median").X
    rows = []
    for seed in range(args.seeds):
        init, _ = make_shared_init(X, seed, K)
        for nepochs in BUDGETS:
            for method in ("emeans", "omeans"):
                fit = fit_method(
                    method, X, seed=seed, k=K, init_centroids=init, nepochs=nepochs
                )
                y = fit.labels
                rows.append(
                    {
                        "seed": seed,
                        "nepochs": nepochs,
                        "method": method,
                        "sse": recompute_sse(X, y),
                        "silhouette": silhouette_score(X, y),
                        "n_splits": fit.params.get("n_splits"),
                        "batch_size": fit.params.get("batch_size"),
                        "alpha0": fit.params.get("alpha0"),
                        "total_steps": fit.n_iter,
                        "closing": fit.params.get("closing_mean"),
                    }
                )
        if (seed + 1) % 10 == 0:
            print(f"seed {seed + 1}/{args.seeds}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "epoch_budget.csv", index=False)
    write_json(
        RESULTS / "epoch_budget_manifest.json",
        {
            "experiment": "epoch_budget_sensitivity",
            "seeds": args.seeds,
            "budgets": list(BUDGETS),
            "methods": ["emeans", "omeans"],
            "k": K,
            "notes": "Each budget re-resolves the reference batch and step laws.",
        },
    )
    print(
        frame.groupby(["method", "nepochs", "batch_size", "total_steps"])[
            ["sse", "silhouette"]
        ]
        .agg(["mean", "std"])
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
