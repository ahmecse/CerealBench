"""Linkage sensitivity: Ward, average, complete, and single on the primary data."""

from __future__ import annotations

from _common import RESULTS, configure_faiss_threads, write_json

import json

import numpy as np
import pandas as pd

from cerealbench.data import FEATURES, prepare_data
from cerealbench.methods import K, LINKAGE_METHODS, fit_method
from cerealbench.metrics import (
    adjusted_rand,
    canonicalize_labels,
    cluster_sizes,
    normalized_mutual_information,
    recompute_sse,
    silhouette_score,
)


def main() -> None:
    configure_faiss_threads()
    data = prepare_data("median")
    X = data.X
    rows = []
    labels = {}
    for method in LINKAGE_METHODS:
        fit = fit_method(method, X, k=K)
        y = canonicalize_labels(fit.labels)
        labels[method] = y
        sizes = cluster_sizes(y, K)
        rows.append(
            {
                "linkage": method,
                "sse": recompute_sse(X, y),
                "silhouette": silhouette_score(X, y),
                "n_nonempty": int((sizes > 0).sum()),
                "min_size": int(sizes.min()),
                "max_size": int(sizes.max()),
                "sizes": json.dumps(sizes.tolist()),
                "fit_ms": fit.fit_seconds * 1000.0,
                "ari_vs_ward": adjusted_rand(y, labels["ward"]),
                "nmi_vs_ward": normalized_mutual_information(y, labels["ward"]),
                "labels": json.dumps(y.tolist()),
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "linkage.csv", index=False)
    np.savez_compressed(RESULTS / "linkage_labels.npz", **labels)
    write_json(
        RESULTS / "linkage_manifest.json",
        {
            "experiment": "linkage_sensitivity",
            "methods": list(LINKAGE_METHODS),
            "features": list(FEATURES),
            "k": K,
            "impute": "median",
            "data": data.to_metadata(),
        },
    )
    print(frame.drop(columns=["labels"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
