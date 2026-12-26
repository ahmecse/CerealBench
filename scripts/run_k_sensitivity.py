"""Exploratory k-sensitivity for the five primary configurations.

The pre-specified benchmark fixes k=6.  This appendix check refits all five
methods at k in {3,4,5,6,8,10} on 30 shared seeds to see whether the ranking
is specific to the pre-specified cluster count.
"""

from __future__ import annotations

import argparse

from _common import RESULTS, configure_faiss_threads, write_json

import numpy as np
import pandas as pd

from cerealbench.data import prepare_data
from cerealbench.methods import MAIN_METHODS, fit_all
from cerealbench.metrics import recompute_sse, silhouette_score

KS = (3, 4, 5, 6, 8, 10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    args = parser.parse_args()
    configure_faiss_threads()
    X = prepare_data("median").X
    rows = []
    for k in KS:
        for seed in range(args.seeds):
            fits = fit_all(X, seed=seed, methods=MAIN_METHODS, k=k)
            for method in MAIN_METHODS:
                y = fits[method].labels
                rows.append(
                    {
                        "k": k,
                        "seed": seed,
                        "method": method,
                        "sse": recompute_sse(X, y),
                        "silhouette": silhouette_score(X, y),
                        "n_nonempty": int(len(np.unique(y))),
                    }
                )
        print(f"k={k} done", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "k_sensitivity.csv", index=False)
    write_json(
        RESULTS / "k_sensitivity_manifest.json",
        {
            "experiment": "k_sensitivity",
            "ks": list(KS),
            "seeds": args.seeds,
            "methods": list(MAIN_METHODS),
            "notes": "Exploratory; the primary benchmark fixes k=6.",
        },
    )
    print(
        frame.groupby(["k", "method"])[["sse", "silhouette"]]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
