"""Run the official o-means CUDA/Triton implementation on the CerealBench data.

This is the optional GPU check for the reference algorithm.  It is separate
from the CPU benchmark in scripts/run_main.py, which uses the audited CPU
port so that all results are reproducible on a CPU-only machine.

Requirements: NVIDIA GPU (compute capability >= 8.0), CUDA-enabled PyTorch,
Triton, and faiss-cpu (for faiss.contrib.e_means.base).  See gpu/README.md.

FAISS 1.16.1 no longer exports ``_SPLIT_EPSILON``, which the pinned o-means
reference imports.  The wrapper restores the pinned value (1e-4 from commit
9ecbf0c) before importing the reference; the reference source is unchanged.

Example on a GPU machine:
    python scripts/run_gpu_omeans.py --seeds 0 1 2
    python scripts/run_gpu_omeans.py --seeds 0 1 2 3 4 --nepochs 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from _common import ROOT, RESULTS, write_json

import numpy as np

# Allow `import o_means_ref` from ./gpu without installing it.
if str(ROOT / "gpu") not in sys.path:
    sys.path.insert(0, str(ROOT / "gpu"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="initialisation seeds (default: 0 1 2)")
    p.add_argument("--nepochs", type=float, default=5.0, help="training budget T (default: 5)")
    p.add_argument("--out", default=None, help="output directory (default: results/gpu_omeans)")
    p.add_argument("--check-only", action="store_true", help="only run the GPU preflight and exit")
    p.add_argument("--deterministic", action="store_true", help="request torch deterministic algorithms")
    return p


def _ensure_faiss_split_epsilon() -> bool:
    """Restore the pinned constant missing from faiss-cpu 1.16.1.

    The reference o-means trainer imports ``_SPLIT_EPSILON`` from
    ``faiss.contrib.e_means.base``.  FAISS 1.16.1 does not export it, although
    the pinned value in the owlgebra-ai/faiss source is 1e-4.  This compatible
    default restores that constant for this process only; the vendored
    reference files remain byte-for-byte unchanged.
    """
    try:
        import faiss.contrib.e_means.base as emeans_base
    except Exception:
        return False
    if hasattr(emeans_base, "_SPLIT_EPSILON"):
        return False
    emeans_base._SPLIT_EPSILON = 1e-4
    return True


def main() -> int:
    args = build_parser().parse_args()
    # Import helper lazily so --help works on CPU-only machines.
    from _gpu_common import load_primary_data, preflight, write_run_outputs

    info = preflight(require_triton=True)
    print("GPU preflight passed:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    if args.check_only:
        return 0

    import torch
    restored_epsilon = _ensure_faiss_split_epsilon()
    if restored_epsilon:
        print(
            "Compatibility note: FAISS 1.16.1 omits _SPLIT_EPSILON required by "
            "the pinned o-means reference. For this run only, restored the "
            "pinned value 1e-4 from owlgebra-ai/faiss commit 9ecbf0c before "
            "importing Omeans."
        )
    from o_means_ref import Omeans
    from cerealbench.methods import K, make_shared_init
    from cerealbench.metrics import cluster_sizes, recompute_sse, silhouette_score

    if args.deterministic:
        torch.use_deterministic_algorithms(True)

    X, names = load_primary_data()
    n, d = X.shape
    xg = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device="cuda")
    if not bool(torch.isfinite(xg).all()):
        raise ValueError("input has non-finite values")
    print(f"Running official Omeans on {n} x {d} data, k={K}, T={args.nepochs}, seeds={args.seeds}")
    print("At k=6 the default schedule sets nlist=nprobe=6, so all cells/centroids are scored.")

    rows = []
    for seed in args.seeds:
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
        init, _ = make_shared_init(X, int(seed), K)
        init_gpu = torch.from_numpy(np.ascontiguousarray(init, dtype=np.float32)).to(device=xg.device)
        model = Omeans(int(d), int(K), nepochs=float(args.nepochs), seed=int(seed))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        centroids, labels = model.train(xg, init_centroids=init_gpu)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        if labels is None:
            raise RuntimeError("Omeans returned no labels; capture_assignments must be enabled")
        y = labels.detach().cpu().numpy().astype(np.int64)
        if y.shape != (n,):
            raise ValueError(f"unexpected label shape: {y.shape}")
        if y.min() < 0 or y.max() >= K:
            raise ValueError(f"labels out of range: {y.min()}..{y.max()}")
        sizes = cluster_sizes(y, K)
        recipe = {k: v for k, v in (model.recipe or {}).items()}
        rows.append(
            {
                "method": "omeans_gpu_reference",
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
                "nlist": recipe.get("nlist"),
                "nprobe": recipe.get("nprobe"),
                "total_steps": recipe.get("total_steps"),
                "closing_mean": recipe.get("closing_mean"),
                "recipe": json.dumps(recipe, default=str, sort_keys=True),
                "gpu": info.get("gpu"),
                "torch": info.get("torch"),
                "cuda": info.get("torch_cuda"),
                "triton": info.get("triton"),
            }
        )
        print(
            f"seed {seed}: SSE={rows[-1]['sse']:.4f}, silhouette={rows[-1]['silhouette']:.4f}, "
            f"sizes={sizes.tolist()}, splits={rows[-1]['n_splits']}, time={elapsed:.3f}s"
        )

    write_run_outputs(
        "omeans",
        rows,
        info,
        args,
        extra={"reference_commit": "9ecbf0c2a2f4ca7a771b552badc145584b09e1a6", "trainer": "o_means_ref (unmodified)"},
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
