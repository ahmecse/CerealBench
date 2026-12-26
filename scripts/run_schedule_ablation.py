"""2x2 schedule ablation for e-means and the CPU o-means port.

The default e-means law picks the quality batch at d=9 (B=1, 385 updates),
whereas o-means' default law picks throughput for n<=2M (B=8, 50 updates).
This script crosses implementation (e-means, o-means) with batch law
(quality, throughput) on 100 shared initializations to separate the effect
of the default schedule from the implementation.
"""

from __future__ import annotations

import argparse

from _common import RESULTS, configure_faiss_threads, write_json

import numpy as np
import pandas as pd

from cerealbench.data import prepare_data
from cerealbench.methods import K, make_shared_init
from cerealbench.methods import fit_method
from cerealbench.metrics import recompute_sse, silhouette_score

ARMS = (
    ("e_quality", "emeans", "quality"),
    ("e_throughput", "emeans", "throughput"),
    ("o_quality", "omeans", "quality"),
    ("o_throughput", "omeans", "throughput"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    args = parser.parse_args()
    configure_faiss_threads()
    X = prepare_data("median").X
    rows = []
    for seed in range(args.seeds):
        init, _ = make_shared_init(X, seed, K)
        for arm, method, law in ARMS:
            fit = fit_method(method, X, seed=seed, k=K, init_centroids=init, batch_law=law)
            y = fit.labels
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "method": method,
                    "batch_law": law,
                    "sse": recompute_sse(X, y),
                    "silhouette": silhouette_score(X, y),
                    "n_splits": fit.params.get("n_splits"),
                    "batch_size": fit.params.get("batch_size"),
                    "alpha0": fit.params.get("alpha0"),
                    "total_steps": fit.n_iter,
                    "fit_ms": fit.fit_seconds * 1000.0,
                }
            )
        if (seed + 1) % 20 == 0:
            print(f"seed {seed + 1}/{args.seeds}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "schedule_ablation.csv", index=False)
    write_json(
        RESULTS / "schedule_ablation_manifest.json",
        {
            "experiment": "two_by_two_schedule_ablation",
            "seeds": args.seeds,
            "arms": [a[0] for a in ARMS],
            "k": K,
            "n": len(X),
            "d": X.shape[1],
            "notes": (
                "At k=6 both nprobe and nlist are 6, so the o-means CPU port uses "
                "exact dense assignment; this ablation isolates schedule, revival rule, "
                "FP16 assignment, and table ordering rather than approximate search."
            ),
        },
    )
    print(
        frame.groupby(["arm", "batch_size", "total_steps"])[["sse", "silhouette", "n_splits"]]
        .agg(["mean", "std"])
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
