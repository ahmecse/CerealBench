"""Shared clustering evaluation metrics for CerealBench.

All scores are computed from the design matrix and final hard labels.  In
particular, SSE never relies on a library's internal objective: cluster
centres are recomputed as arithmetic means of the rows assigned to each
cluster, so the quantity is comparable across partitioning and hierarchical
methods.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score as _sklearn_silhouette,
)


def _validate_labels(labels: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) != n:
        raise ValueError(f"Expected {n} labels, got shape {y.shape}")
    if len(np.unique(y)) < 2:
        raise ValueError("At least two clusters are required")
    return y.astype(np.int64, copy=False)


def recompute_centroids(X: np.ndarray, labels: np.ndarray, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Recompute cluster means from hard labels.

    Returns ``(ids, centroids)`` where ``ids`` are sorted non-empty cluster
    identifiers and rows of ``centroids`` follow that order.  The SSE below
    only needs the per-row assigned mean; centroids are returned for
    diagnostics and composition analyses.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(labels)
    unique = np.unique(y)
    if k is not None and len(unique) != k:
        raise ValueError(f"Expected {k} non-empty clusters, found {len(unique)}")
    centroids = np.vstack([X[y == label].mean(axis=0) for label in unique])
    return unique, centroids


def recompute_sse(X: np.ndarray, labels: np.ndarray, k: int | None = None) -> float:
    """Within-cluster sum of squared Euclidean distances to cluster means."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(labels)
    unique, centroids = recompute_centroids(X, y, k=k)
    # Map each label to its row in ``unique``; labels are arbitrary integers.
    inverse = np.searchsorted(unique, y)
    return float(np.square(X - centroids[inverse]).sum())


def total_sum_of_squares(X: np.ndarray) -> float:
    """Uncentred total sum of squares around the global mean."""
    X = np.asarray(X, dtype=np.float64)
    return float(np.square(X - X.mean(axis=0)).sum())


def cluster_sizes(labels: np.ndarray, k: int) -> np.ndarray:
    """Cluster counts in sorted label order; includes zero-count clusters."""
    y = np.asarray(labels)
    return np.bincount(y, minlength=k).astype(np.int64)


def silhouette_score(X: np.ndarray, labels: np.ndarray, k: int | None = None) -> float:
    """Mean Euclidean silhouette (Rousseeuw, 1987); singleton scores are 0."""
    X = np.asarray(X, dtype=np.float64)
    y = _validate_labels(labels, len(X))
    unique = np.unique(y)
    if k is not None and len(unique) != k:
        raise ValueError(f"Expected {k} non-empty clusters, found {len(unique)}")
    if len(unique) < 2:
        raise ValueError("Silhouette requires at least two clusters")
    return float(_sklearn_silhouette(X, y, metric="euclidean"))


def adjusted_rand(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(adjusted_rand_score(np.asarray(y_true), np.asarray(y_pred)))


def normalized_mutual_information(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Arithmetic-mean NMI with the conventional sklearn AMI convention."""
    return float(
        normalized_mutual_info_score(
            np.asarray(y_true), np.asarray(y_pred), average_method="arithmetic"
        )
    )


def canonicalize_labels(labels: np.ndarray) -> np.ndarray:
    """Rename clusters 0..k-1 by decreasing size, ties by first occurrence.

    This makes saved representative partitions human-readable and comparable
    up to the arbitrary cluster-name permutation, without changing ARI.
    """
    y = np.asarray(labels)
    unique, counts = np.unique(y, return_counts=True)
    first_seen = {label: int(np.flatnonzero(y == label)[0]) for label in unique}
    order = sorted(unique.tolist(), key=lambda lab: (-counts[np.flatnonzero(unique == lab)[0]], first_seen[lab]))
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping[int(label)] for label in y], dtype=np.int64)


def mean_pairwise_ari(
    label_sets: Sequence[np.ndarray], indices: Sequence[np.ndarray] | None = None
) -> tuple[float, float, int]:
    """Mean and SD of ARI over all unordered pairs of labelings.

    If ``indices`` is supplied, pair ``(a, b)`` is scored only on rows in
    ``indices[a] ∩ indices[b]``.  This is the subsampling stability estimand:
    two independently perturbed fits may only be compared where both were
    fitted on the same cereal.
    """
    m = len(label_sets)
    if m < 2:
        raise ValueError("Need at least two labelings for pairwise ARI")
    if indices is not None and len(indices) != m:
        raise ValueError("indices must align with label_sets")
    values: list[float] = []
    if indices is None:
        arrays = [np.asarray(y) for y in label_sets]
        for a in range(m):
            for b in range(a + 1, m):
                values.append(adjusted_rand(arrays[a], arrays[b]))
    else:
        # Each label array is indexed by global row id; ``indices[a]`` lists
        # the in-bag row ids for fit a.  Score each pair only on row ids in
        # both subsamples.  (This helper is used by tests and external
        # re-analyses; the main subsample script computes the same quantity
        # with an explicit pairwise loop.)
        arrays = [np.asarray(y) for y in label_sets]
        for a in range(m):
            for b in range(a + 1, m):
                common = np.intersect1d(
                    np.asarray(indices[a], dtype=int),
                    np.asarray(indices[b], dtype=int),
                    assume_unique=False,
                )
                if len(common) < 2:
                    raise ValueError("Pair of subsamples shares too few rows")
                ya = arrays[a][common]
                yb = arrays[b][common]
                # Guard against degenerate labelings on tiny intersections.
                if len(np.unique(ya)) < 2 or len(np.unique(yb)) < 2:
                    raise ValueError("ARI is undefined on an intersection with one cluster")
                values.append(adjusted_rand(ya, yb))
    arr = np.asarray(values, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), sd, int(len(arr))
