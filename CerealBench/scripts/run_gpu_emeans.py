"""Run the official FAISS e-means GPU implementation on the CerealBench data.

The reference e-means GPU path uses a CUDA PyTorch tensor and Triton/Torch
assignment kernels from faiss.contrib.e_means.  It is the counterpart to
scripts/run_gpu_omeans.py for the GPU-side check described in gpu/README.md.

Requirements: NVIDIA GPU (compute capability >= 8.0), CUDA-enabled PyTorch,
Triton, and faiss-cpu==1.16.1.  On CPU the paper uses NumpyEmeans (see
scripts/run_main.py).

Example:
    python scripts/run_gpu_emeans.py --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from _common import ROOT, write_json

import numpy as np


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="initialisation seeds (default: 0 1 2)")
    p.add_argument("--nepochs", type=float, default=5.0, help="training budget T (default: 5)")
    p.add_argument("--out", default=None, help="output directory (default: results/gpu_emeans)")
    p.add_argument("--check-only", action="store_true", help="only run the GPU preflight and exit")
    p.add_argument("--deterministic", action="store_true", help="request torch deterministic algorithms")
    return p


def main() -> int:
    args = build_parser().parse_args()
    from _gpu_common import load_primary_data, preflight, write_run_outputs

    info = preflight(require_triton=True)
    print("GPU preflight passed:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    if args.check_only:
        return 0

    import torch
    from faiss.contrib.e_means import Emeans
    from cerealbench.methods import K, make_shared_init
    from cerealbench.metrics import cluster_sizes, recompute_sse, silhouette_score

    if args.deterministic:
        torch.use_deterministic_algorithms(True)

    X, names = load_primary_data()
    n, d = X.shape
    xg = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device="cuda")
    if not bool(torch.isfinite(xg).all()):
        raise ValueError("input has non-finite values")
    print(f"Running official FAISS Emeans on {n} x {d} data, k={K}, T={args.nepochs}, seeds={args.seeds}")

    rows = []
    for seed in args.seeds:
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        init, _ = make_shared_init(X, int(seed), K)
        init_gpu = torch.from_numpy(np.ascontiguousarray(init, dtype=np.float32)).to(device=xg.device)
        model = Emeans(int(d), int(K), nepochs=float(args.nepochs), seed=int(seed))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        centroids, labels = model.train(xg, init_centroids=init_gpu)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if labels is None:
            raise RuntimeError("Emeans returned no labels; capture_assignments must be enabled")
        y = labels.detach().cpu().numpy().astype(np.int64)
        if y.shape != (n,):
            raise ValueError(f"unexpected label shape: {y.shape}")
        if y.min() < 0 or y.max() >= K:
            raise ValueError(f"labels out of range: {y.min()}..{y.max()}")
        sizes = cluster_sizes(y, K)
        recipe = {k: v for k, v in (model.recipe or {}).items()}
        rows.append(
            {
                "method": "emeans_gpu_reference",
                "seed": int(seed),
                "n": int(n),
                "d": int(d),
                "k": int(K),
                "nepochs": float(args.nepochs),
                "sse": recompute_sse(X, y),
                "silhouette": silhouette_score(X, y),
                "n_nonempty": int((sizes > 0).sum()),
                "min_cluster_size": int(sizes.min()),
                "max_cluster_size": int(sizes.max()),
                "n_splits": int(getattr(model, "n_splits", 0)),
                "elapsed_seconds": float(elapsed),
                "batch_size": recipe.get("batch_size"),
                "alpha0": recipe.get("alpha0"),
                "total_steps": recipe.get("total_steps"),
                "assignment_backend": recipe.get("assignment_backend"),
                "recipe": json.dumps(recipe, default=str, sort_keys=True),
                "gpu": info.get("gpu"),
                "torch": info.get("torch"),
                "cuda": info.get("torch_cuda"),
                "triton": info.get("triton"),
            }
        )
        print(
            f"seed {seed}: SSE={rows[-1]['sse']:.4f}, silhouette={rows[-1]['silhouette']:.4f}, "
            f"sizes={sizes.tolist()}, splits={rows[-1]['n_splits']}, backend={rows[-1]['assignment_backend']}, time={elapsed:.3f}s"
        )

    write_run_outputs(
        "emeans",
        rows,
        info,
        args,
        extra={"trainer": "faiss.contrib.e_means.Emeans (GPU)", "faiss_version": info.get("faiss")},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
