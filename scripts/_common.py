"""Shared bootstrap for experiment scripts.

Import this module before NumPy/scikit-learn/FAISS.  It pins the BLAS,
OpenMP, and FAISS thread pools to one thread so that runs are deterministic
and timings are not confounded by oversubscription on the two-core host.
"""

from __future__ import annotations

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import json
import platform
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
PAPER = ROOT / "paper"


def configure_faiss_threads() -> None:
    """Pin FAISS's OpenMP pool after import; harmless if FAISS is absent."""
    try:
        import faiss

        faiss.omp_set_num_threads(1)
    except ImportError:
        pass


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def environment_info() -> dict[str, Any]:
    import faiss
    import matplotlib
    import pandas
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pandas": pandas.__version__,
        "matplotlib": matplotlib.__version__,
        "faiss_cpu": faiss.__version__,
        "threads": {
            "omp": os.environ.get("OMP_NUM_THREADS"),
            "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
            "mkl": os.environ.get("MKL_NUM_THREADS"),
            "faiss": 1,
        },
    }


def format_float(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"
