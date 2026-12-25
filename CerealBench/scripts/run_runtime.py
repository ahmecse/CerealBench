"""Single-threaded wall-clock timing of each CerealBench fit call.

Each configuration runs in its own fresh worker process, after warm-up, so
imports and lazy initialization are not charged to the estimate.  We report
the median and IQR over repeated fits on the primary 77x9 matrix.  The
o-means number is for our NumPy CPU port, *not* the CUDA/Triton reference;
e-means is the FAISS CPU reference.  These numbers characterise this
implementation and host, and are not evidence about GPU o-means speed.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

from _common import RESULTS, configure_faiss_threads, environment_info, write_json

import numpy as np
import pandas as pd

ALL_TIMED = (
    "kmeans_random",
    "kmeans_pp",
    "emeans",
    "omeans",
    "ward",
    "average",
    "complete",
    "single",
)
WARMUP = 8
BOOTSTRAP_REPS = 5000


def worker(method: str, repeats: int, warmup: int) -> int:
    configure_faiss_threads()
    from cerealbench.data import prepare_data
    from cerealbench.methods import K, fit_method

    X = prepare_data("median").X
    for _ in range(warmup):
        fit_method(method, X, seed=0, k=K)
    records = []
    gc.collect()
    gc.disable()
    try:
        for r in range(repeats):
            t0 = time.perf_counter()
            c0 = time.process_time()
            fit_method(method, X, seed=0, k=K)
            wall = (time.perf_counter() - t0) * 1000.0
            cpu = (time.process_time() - c0) * 1000.0
            records.append({"repeat": r, "wall_ms": wall, "cpu_ms": cpu})
    finally:
        gc.enable()
    print("CEREALBENCH_RESULT=" + json.dumps(records), flush=True)
    return 0


def summarize(method: str, raw: pd.DataFrame) -> dict:
    wall = raw["wall_ms"].to_numpy()
    cpu = raw["cpu_ms"].to_numpy()
    rng = np.random.default_rng(2026)
    boot = wall[rng.integers(0, len(wall), size=(BOOTSTRAP_REPS, len(wall)))].mean(axis=1)
    boot_med = np.median(
        wall[rng.integers(0, len(wall), size=(BOOTSTRAP_REPS, len(wall)))], axis=1
    )
    return {
        "method": method,
        "repeats": int(len(wall)),
        "median_ms": float(np.median(wall)),
        "q1_ms": float(np.quantile(wall, 0.25)),
        "q3_ms": float(np.quantile(wall, 0.75)),
        "iqr_ms": float(np.quantile(wall, 0.75) - np.quantile(wall, 0.25)),
        "mean_ms": float(wall.mean()),
        "sd_ms": float(wall.std(ddof=1)),
        "mean_ci_low_ms": float(np.quantile(boot, 0.025)),
        "mean_ci_high_ms": float(np.quantile(boot, 0.975)),
        "median_ci_low_ms": float(np.quantile(boot_med, 0.025)),
        "median_ci_high_ms": float(np.quantile(boot_med, 0.975)),
        "cpu_median_ms": float(np.median(cpu)),
        "min_ms": float(wall.min()),
        "max_ms": float(wall.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--worker", default=None)
    parser.add_argument("--worker-repeats", type=int, default=120)
    parser.add_argument("--worker-warmup", type=int, default=WARMUP)
    args = parser.parse_args()
    if args.worker:
        raise SystemExit(worker(args.worker, args.worker_repeats, args.worker_warmup))

    rows = []
    summary = []
    for method in ALL_TIMED:
        proc = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                method,
                "--worker-repeats",
                str(args.repeats),
                "--worker-warmup",
                str(args.warmup),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith("CEREALBENCH_RESULT="):
                payload = json.loads(line.split("=", 1)[1])
        if payload is None:
            raise RuntimeError(f"No timing payload for {method}: {proc.stderr[-500:]}")
        raw = pd.DataFrame(payload)
        raw["method"] = method
        rows.append(raw)
        s = summarize(method, raw)
        summary.append(s)
        print(f"{method:14s} median={s['median_ms']:.2f} ms  IQR=[{s['q1_ms']:.2f}, {s['q3_ms']:.2f}]", flush=True)

    raw_all = pd.concat(rows, ignore_index=True)[["method", "repeat", "wall_ms", "cpu_ms"]]
    raw_all.to_csv(RESULTS / "runtime_raw.csv", index=False)
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(RESULTS / "runtime.csv", index=False)
    write_json(
        RESULTS / "runtime_manifest.json",
        {
            "experiment": "single_threaded_runtime",
            "warmup_fits": args.warmup,
            "measured_fits": args.repeats,
            "fit_call": "cerealbench.methods.fit_method(method, X, seed=0, k=6) on primary 77x9 matrix",
            "includes": ["model construction", "training", "final centroid recomputation in FitResult"],
            "excludes": ["CSV loading", "imputation", "Min-Max scaling", "metric evaluation"],
            "threads": 1,
            "environment": environment_info(),
            "comparability_notes": (
                "e-means is the FAISS CPU reference implementation; o-means is the "
                "NumPy CPU port (not CUDA/Triton). Absolute times are host- and "
                "implementation-specific and must not be read as an algorithm-speed "
                "comparison against the GPU o-means reference."
            ),
        },
    )
    print(summary_frame[["method", "median_ms", "q1_ms", "q3_ms", "mean_ms", "cpu_median_ms"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
