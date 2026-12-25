"""CerealBench: a small-data clustering benchmark on the 80 Cereals dataset."""

from .data import FEATURES, prepare_data
from .metrics import cluster_sizes, recompute_sse, silhouette_score

__all__ = [
    "FEATURES",
    "prepare_data",
    "cluster_sizes",
    "recompute_sse",
    "silhouette_score",
]

__version__ = "1.0.0"
