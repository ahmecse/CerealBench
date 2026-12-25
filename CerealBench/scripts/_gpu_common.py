"""Shared preflight and I/O helpers for the optional GPU reference runs.

The official o-means trainer and FAISS's GPU e-means path require a CUDA
PyTorch installation and Triton (NVIDIA compute capability >= 8.0).  This
module performs a clear preflight before importing those trainers so that a
CPU-only machine gets an actionable message instead of a traceback.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from _common import ROOT, RESULTS, write_json

import numpy as np
import pandas as pd


def _fail(message: str) -> "NoReturn":  # type: ignore[name-defined]
    print("\nGPU stack is not ready:\n" + message, file=sys.stderr)
    raise SystemExit(2)


def preflight(require_triton: bool = True) -> dict:
    """Check CUDA, PyTorch, Triton, and the GPU before importing the model."""
    try:
        import torch
    except ImportError:
        _fail(
            "PyTorch is not installed. Install the CUDA build for your GPU, e.g. on Linux/WSL2:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu128\n"
            "Then install Triton (normally included with CUDA PyTorch Linux wheels) and retry."
        )
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if not torch.cuda.is_available():
        _fail(
            "torch.cuda.is_available() is False. This host has no usable NVIDIA GPU in this process.\n"
            "The official o-means trainer requires a float32 CUDA tensor and Triton kernels; it cannot run on CPU.\n"
            "For CPU reproduction of the paper, use scripts/run_main.py and the CPU port documented in notes/omeans_port.md."
        )
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    info.update(
        {
            "gpu": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_gb": round(props.total_memory / 2**30, 2),
        }
    )
    if props.major < 8:
        _fail(
            f"GPU compute capability is {props.major}.{props.minor}; the reference documents compute capability >= 8.0\n"
            "for the o-means Triton kernels and modern e-means kernels. Use a newer NVIDIA GPU or the CPU reference."
        )
    triton_version = None
    try:
        import triton

        triton_version = getattr(triton, "__version__", "installed")
    except ImportError:
        if require_triton:
            _fail(
                "Triton is not importable. The o-means GPU reference is Triton-based.\n"
                "On Linux/WSL2 install the CUDA PyTorch wheel that bundles Triton, or `pip install triton`.\n"
                "Native Windows PyTorch wheels may not provide Triton; WSL2/Linux is the recommended route."
            )
    info["triton"] = triton_version
    try:
        import faiss

        info["faiss"] = faiss.__version__
    except ImportError:
        info["faiss"] = None
    return info


def load_primary_data():
    from cerealbench.data import prepare_data

    data = prepare_data("median")
    return data.X, data.names


def write_run_outputs(
    method: str,
    rows: list[dict],
    info: dict,
    args,
    extra: dict | None = None,
) -> Path:
    """Write per-seed CSV and a manifest; never overwrite the CPU results."""
    out_dir = Path(args.out) if args.out else RESULTS / f"gpu_{method}"
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    csv_path = out_dir / f"{method}_gpu_runs.csv"
    frame.to_csv(csv_path, index=False)
    manifest = {
        "method": method,
        "data": "CerealBench primary: n=77, d=9, k=6, median imputation, Min-Max scaling",
        "initialization": "shared random rows per seed via cerealbench.methods.make_shared_init",
        "reference": "official GPU implementation, unmodified (see gpu/README.md)",
        "environment": info,
        "args": vars(args),
        "rows": len(rows),
    }
    if extra:
        manifest.update(extra)
    write_json(out_dir / f"{method}_gpu_manifest.json", manifest)
    print(f"\nWrote {csv_path}")
    print(frame.drop(columns=[c for c in ["recipe"] if c in frame.columns], errors="ignore").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    return csv_path
