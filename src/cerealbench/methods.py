"""Clustering configurations compared by CerealBench.

The stochastic configurations share a common random initialization on each
seed: the same six rows of the scaled matrix start ``k-means`` (random),
``e-means``, and the CPU ``o-means`` port.  ``k-means++`` uses its standard
data-dependent seeding.  Hierarchical configurations are deterministic.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans

from .metrics import recompute_centroids

K = 6
NEPOCHS = 5

STOCHASTIC_METHODS: tuple[str, ...] = (
    "kmeans_random",
    "kmeans_pp",
    "emeans",
    "omeans",
)
MAIN_METHODS: tuple[str, ...] = (*STOCHASTIC_METHODS, "ward")
LINKAGE_METHODS: tuple[str, ...] = ("ward", "average", "complete", "single")

DISPLAY_NAMES: dict[str, str] = {
    "kmeans_random": "k-means (random)",
    "kmeans_pp": "k-means++",
    "emeans": "e-means",
    "omeans": "o-means$^\\dagger$",
    "ward": "Ward",
    "average": "Average",
    "complete": "Complete",
    "single": "Single",
}


@dataclass
class FitResult:
    """One clustering fit and the information needed to audit it."""

    method: str
    labels: np.ndarray
    centroids: np.ndarray
    fit_seconds: float
    n_iter: int | None = None
    params: dict[str, Any] = field(default_factory=dict)
    native_centroids: np.ndarray | None = None


def make_shared_init(X: np.ndarray, seed: int, k: int = K) -> tuple[np.ndarray, np.ndarray]:
    """Draw six distinct rows for the shared random initialization.

    Uses ``RandomState(seed).permutation(n)[:k]``, exactly the default
    random-row initialization of the reference e-means implementation.
    """
    X = np.asarray(X, dtype=np.float32)
    if not 1 <= k <= len(X):
        raise ValueError(f"Need 1 <= k <= n, got k={k}, n={len(X)}")
    idx = np.random.RandomState(int(seed)).permutation(len(X))[:k]
    return X[idx].copy(), idx.astype(np.int64)


def _emeans_recipe(model: Any) -> dict[str, Any]:
    recipe = dict(model.recipe or {})
    wanted = (
        "batch_law",
        "batch_size",
        "alpha0",
        "total_steps",
        "unused_threshold",
        "nepochs",
        "seed",
    )
    return {key: recipe.get(key) for key in wanted if key in recipe}


def fit_method(
    method: str,
    X: np.ndarray,
    *,
    seed: int = 0,
    k: int = K,
    init_centroids: np.ndarray | None = None,
    nepochs: int = NEPOCHS,
    batch_law: str | None = None,
) -> FitResult:
    """Fit one named configuration on scaled data ``X``.

    ``batch_law`` optionally overrides the automatic law for e-means/o-means;
    the primary benchmark leaves it as ``None`` (their defaults).
    """
    X = np.ascontiguousarray(X, dtype=np.float32)
    n, d = X.shape

    if method in {"kmeans_random", "emeans", "omeans"} and init_centroids is None:
        init_centroids, _ = make_shared_init(X, seed, k)

    if method in {"ward", "average", "complete", "single"}:
        t0 = time.perf_counter()
        model = AgglomerativeClustering(
            n_clusters=k, linkage=method, metric="euclidean"
        ).fit(X)
        elapsed = time.perf_counter() - t0
        labels = np.asarray(model.labels_, dtype=np.int64)
        _, centroids = recompute_centroids(X, labels, k=k)
        return FitResult(
            method=method,
            labels=labels,
            centroids=centroids,
            fit_seconds=float(elapsed),
            n_iter=None,
            params={"linkage": method, "metric": "euclidean", "n_clusters": k},
            native_centroids=None,
        )

    if method == "kmeans_random":
        t0 = time.perf_counter()
        model = KMeans(
            n_clusters=k,
            init=np.asarray(init_centroids, dtype=np.float64),
            n_init=1,
            max_iter=300,
            tol=1e-4,
            algorithm="lloyd",
            random_state=int(seed),
        ).fit(X)
        elapsed = time.perf_counter() - t0
        labels = np.asarray(model.labels_, dtype=np.int64)
        _, centroids = recompute_centroids(X, labels, k=k)
        return FitResult(
            method=method,
            labels=labels,
            centroids=centroids,
            fit_seconds=float(elapsed),
            n_iter=int(model.n_iter_),
            params={
                "init": "shared_random_rows",
                "n_init": 1,
                "max_iter": 300,
                "tol": 1e-4,
                "algorithm": "lloyd",
                "seed": int(seed),
            },
            native_centroids=np.asarray(model.cluster_centers_, dtype=np.float32).copy(),
        )

    if method == "kmeans_pp":
        t0 = time.perf_counter()
        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=1,
            max_iter=300,
            tol=1e-4,
            algorithm="lloyd",
            random_state=int(seed),
        ).fit(X)
        elapsed = time.perf_counter() - t0
        labels = np.asarray(model.labels_, dtype=np.int64)
        _, centroids = recompute_centroids(X, labels, k=k)
        return FitResult(
            method=method,
            labels=labels,
            centroids=centroids,
            fit_seconds=float(elapsed),
            n_iter=int(model.n_iter_),
            params={
                "init": "k-means++",
                "n_init": 1,
                "max_iter": 300,
                "tol": 1e-4,
                "algorithm": "lloyd",
                "seed": int(seed),
            },
            native_centroids=np.asarray(model.cluster_centers_, dtype=np.float32).copy(),
        )

    if method == "emeans":
        # Imported lazily so hierarchical/k-means-only runs do not pay the
        # FAISS import cost and so the optional dependency is explicit.
        from faiss.contrib.e_means import NumpyEmeans

        model = NumpyEmeans(
            int(d),
            int(k),
            nepochs=float(nepochs),
            batch_law=batch_law or "auto",
            seed=int(seed),
            capture_assignments=True,
        )
        t0 = time.perf_counter()
        model.train(X, init_centroids=np.asarray(init_centroids, dtype=np.float32))
        elapsed = time.perf_counter() - t0
        labels = np.asarray(model.assignments, dtype=np.int64)
        _, centroids = recompute_centroids(X, labels)
        return FitResult(
            method=method,
            labels=labels,
            centroids=centroids,
            fit_seconds=float(elapsed),
            n_iter=int(model.recipe.get("total_steps", 0)),
            params={
                "init": "shared_random_rows",
                "auto_batch_law": "quality for d<=16",
                "requested_batch_law": batch_law or "auto",
                "seed": int(seed),
                "nepochs": float(nepochs),
                "n_splits": int(getattr(model, "n_splits", 0)),
                **_emeans_recipe(model),
            },
            native_centroids=np.asarray(model.centroids, dtype=np.float32).copy(),
        )

    if method == "omeans":
        # CPU reimplementation of the CUDA/Triton reference; see
        # cerealbench.omeans_cpu and notes/omeans_port.md.
        from .omeans_cpu import OmeansCPU

        model = OmeansCPU(
            int(d),
            int(k),
            nepochs=float(nepochs),
            batch_law=batch_law or "auto",
            seed=int(seed),
        )
        t0 = time.perf_counter()
        model.train(X, init_centroids=np.asarray(init_centroids, dtype=np.float32))
        elapsed = time.perf_counter() - t0
        labels = np.asarray(model.assignments, dtype=np.int64)
        _, centroids = recompute_centroids(X, labels)
        recipe = dict(model.recipe or {})
        return FitResult(
            method=method,
            labels=labels,
            centroids=centroids,
            fit_seconds=float(elapsed),
            n_iter=int(recipe.get("total_steps", 0)),
            params={
                "init": "shared_random_rows",
                "implementation": "CPU port of CUDA/Triton reference",
                "seed": int(seed),
                "nepochs": float(nepochs),
                "n_splits": int(getattr(model, "n_splits", 0)),
                **recipe,
            },
            native_centroids=np.asarray(model.centroids, dtype=np.float32).copy(),
        )

    raise ValueError(f"Unknown method: {method!r}")


def fit_all(
    X: np.ndarray,
    seed: int = 0,
    methods: tuple[str, ...] = MAIN_METHODS,
    k: int = K,
    nepochs: int = NEPOCHS,
    batch_law: str | None = None,
) -> dict[str, FitResult]:
    """Fit several configurations with one shared random initialization."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    init, _ = make_shared_init(X, seed, k)
    return {
        method: fit_method(
            method,
            X,
            seed=seed,
            k=k,
            init_centroids=init if method in {"kmeans_random", "emeans", "omeans"} else None,
            nepochs=nepochs,
            batch_law=batch_law,
        )
        for method in methods
    }
