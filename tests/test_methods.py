"""End-to-end tests for the five primary configurations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cerealbench.data import prepare_data
from cerealbench.methods import (
    K,
    MAIN_METHODS,
    fit_all,
    fit_method,
    make_shared_init,
)
from cerealbench.metrics import recompute_sse, silhouette_score


class TestMethods(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.X = prepare_data("median").X

    def test_all_five_run_and_return_six_clusters(self) -> None:
        fits = fit_all(self.X, seed=0)
        self.assertEqual(set(fits), set(MAIN_METHODS))
        for method in MAIN_METHODS:
            fit = fits[method]
            self.assertEqual(fit.labels.shape, (77,))
            self.assertEqual(len(np.unique(fit.labels)), 6, method)
            self.assertEqual(fit.centroids.shape, (6, 9))
            self.assertTrue(np.isfinite(recompute_sse(self.X, fit.labels)))
            score = silhouette_score(self.X, fit.labels)
            self.assertTrue(-1.0 <= score <= 1.0)

    def test_shared_initialization_and_recipes(self) -> None:
        fits = fit_all(self.X, seed=0)
        init, _ = make_shared_init(self.X, 0)
        self.assertEqual(init.shape, (6, 9))
        # e-means resolves quality B=1 / 385 updates; o-means throughput B=8 / 50.
        self.assertEqual(fits["emeans"].params["batch_law"], "quality")
        self.assertEqual(fits["emeans"].params["batch_size"], 1.0)
        self.assertEqual(fits["emeans"].n_iter, 385)
        self.assertEqual(fits["omeans"].params["batch_law"], "throughput")
        self.assertEqual(fits["omeans"].params["batch_size"], 8.0)
        self.assertEqual(fits["omeans"].n_iter, 50)
        self.assertEqual(fits["kmeans_random"].params["init"], "shared_random_rows")

    def test_repeatability(self) -> None:
        a = fit_all(self.X, seed=7)
        b = fit_all(self.X, seed=7)
        for method in MAIN_METHODS:
            np.testing.assert_array_equal(a[method].labels, b[method].labels, err_msg=method)
        # Different seeds can change partitions for stochastic methods.
        c = fit_method("emeans", self.X, seed=8)
        self.assertEqual(c.labels.shape, (77,))

    def test_ward_deterministic_and_linkages(self) -> None:
        w1 = fit_method("ward", self.X)
        w2 = fit_method("ward", self.X)
        np.testing.assert_array_equal(w1.labels, w2.labels)
        self.assertAlmostEqual(recompute_sse(self.X, w1.labels), 12.705197, places=5)
        self.assertAlmostEqual(silhouette_score(self.X, w1.labels), 0.3131, places=4)
        for method in ("average", "complete", "single"):
            fit = fit_method(method, self.X)
            self.assertEqual(len(np.unique(fit.labels)), 6, method)
            self.assertTrue(np.isfinite(recompute_sse(self.X, fit.labels)))


if __name__ == "__main__":
    unittest.main()
