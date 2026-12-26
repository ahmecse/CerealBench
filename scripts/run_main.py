"""Main repeated-seed benchmark for CerealBench.

Fits five configurations on the primary median-imputed, Min--Max-scaled
design matrix for seeds 0..99.  Random-initialized configurations share the
same six starting rows on each seed.  Writes one row per (seed, method),
saved labels, and a machine-readable design manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from _common import RESULTS, configure_faiss_threads, environment_info, write_json

import numpy as np
import pandas as pd

from cerealbench.data import FEATURES, prepare_data
from cerealbench.methods import K, MAIN_METHODS, fit_all, make_shared_init
from cerealbench.metrics import (
    canonicalize_labels,
    cluster_sizes,
    recompute_sse,
    silhouette_score,
    total_sum_of_squares,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--impute", default="median", choices=["median", "mean", "complete"])
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    configure_faiss_threads()
    data = prepare_data(args.impute)
    X = data.X
    tss = total_sum_of_squares(X)
    labels_store: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    start = time.perf_counter()
    for seed in range(args.seeds):
        _, init_idx = make_shared_init(X, seed, K)
        fits = fit_all(X, seed=seed, methods=MAIN_METHODS, k=K)
        for method in MAIN_METHODS:
            fit = fits[method]
            y = fit.labels
            labels_store[f"{method}__seed{seed}"] = y
            sizes = cluster_sizes(y, K)
            n_nonempty = int((sizes > 0).sum())
            row = {
                "seed": seed,
                "method": method,
                "impute": args.impute,
                "n": int(X.shape[0]),
                "d": int(X.shape[1]),
                "sse": recompute_sse(X, y),
                "tss": tss,
                "sse_over_tss": recompute_sse(X, y) / tss,
                "silhouette": silhouette_score(X, y),
                "n_nonempty": n_nonempty,
                "min_cluster_size": int(sizes.min()),
                "max_cluster_size": int(sizes.max()),
                "sizes": json.dumps(sizes.tolist()),
                "fit_ms": fit.fit_seconds * 1000.0,
                "n_iter": fit.n_iter,
                "n_splits": fit.params.get("n_splits"),
                "batch_size": fit.params.get("batch_size"),
                "alpha0": fit.params.get("alpha0"),
                "params": json.dumps(fit.params, sort_keys=True),
                "init_rows": json.dumps(init_idx.tolist()),
            }
            # Diagnostic: how often the native labels equal a full scan to the
            # method's returned final centroids, and the SSE of that reassigned
            # partition.  Primary scores always use the native labels.
            if fit.native_centroids is not None:
                distances = np.square(
                    X[:, None, :].astype(np.float64) - fit.native_centroids[None, :, :].astype(np.float64)
                ).sum(axis=2)
                nearest = np.argmin(distances, axis=1).astype(np.int64)
                row["nearest_centroid_agreement"] = float(np.mean(nearest == y))
                row["sse_nearest_centroid"] = recompute_sse(X, nearest)
            else:
                row["nearest_centroid_agreement"] = np.nan
                row["sse_nearest_centroid"] = np.nan
            rows.append(row)
        print(
            f"seed {seed:3d}/{args.seeds - 1}: "
            + " ".join(f"{m}={rows[-len(MAIN_METHODS) + i]['sse']:.4f}" for i, m in enumerate(MAIN_METHODS)),
            flush=True,
        )
    duration = time.perf_counter() - start
    suffix = args.tag if args.tag else args.impute
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / f"main_{suffix}.csv", index=False)
    # Save canonicalized labels for downstream agreement analysis.  Labels are
    # invariant to renaming for ARI/NMI, but canonicalizing is convenient for
    # saved representative partitions.
    np.savez_compressed(
        RESULTS / f"main_labels_{suffix}.npz",
        **{key: canonicalize_labels(val) for key, val in labels_store.items()},
    )
    manifest = {
        "experiment": "main_repeated_seeds",
        "seeds": args.seeds,
        "seed_range": [0, args.seeds - 1],
        "impute": args.impute,
        "methods": list(MAIN_METHODS),
        "features": list(FEATURES),
        "k": K,
        "nepochs": 5,
        "shared_random_init": True,
        "duration_seconds": duration,
        "data": data.to_metadata(),
        "environment": environment_info(),
    }
    write_json(RESULTS / f"main_manifest_{suffix}.json", manifest)
    print(f"Wrote results/main_{suffix}.csv ({len(frame)} rows) in {duration:.1f}s")


if __name__ == "__main__":
    main()
