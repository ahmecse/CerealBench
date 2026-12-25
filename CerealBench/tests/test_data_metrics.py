"""Unit tests for data preparation and shared metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cerealbench.data import FEATURES, prepare_data
from cerealbench.metrics import (
    adjusted_rand,
    canonicalize_labels,
    cluster_sizes,
    mean_pairwise_ari,
    normalized_mutual_information,
    recompute_sse,
    silhouette_score,
    total_sum_of_squares,
)


class TestData(unittest.TestCase):
    def test_primary_shape_and_bounds(self) -> None:
        data = prepare_data("median")
        self.assertEqual(data.X.shape, (77, 9))
        self.assertEqual(data.features, FEATURES)
        self.assertEqual(data.n_missing_cells, 4)
        self.assertEqual(data.n_complete_case_rows, 74)
        self.assertEqual(data.missing_by_feature, {"calories": 0, "protein": 0, "fat": 0, "sodium": 0, "fiber": 0, "carbo": 1, "sugars": 1, "potass": 2, "vitamins": 0})
        for feature, expected in {"carbo": 14.5, "sugars": 7.0, "potass": 90.0}.items():
            self.assertEqual(data.imputed_values[feature], expected)
        self.assertTrue(np.isfinite(data.X).all())
        self.assertGreaterEqual(float(data.X.min()), 0.0)
        self.assertLessEqual(float(data.X.max()), 1.0)
        self.assertEqual(len(set(data.names.tolist())), 77)

    def test_other_policies(self) -> None:
        mean = prepare_data("mean")
        complete = prepare_data("complete")
        self.assertEqual(mean.X.shape, (77, 9))
        self.assertEqual(complete.X.shape, (74, 9))
        self.assertEqual(complete.n_missing_cells, 4)
        self.assertFalse(np.any(complete.frame[list(FEATURES)].to_numpy() == -1))

    def test_unknown_policy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            prepare_data("mode")  # type: ignore[arg-type]


class TestMetrics(unittest.TestCase):
    def setUp(self) -> None:
        self.X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 10.0], [10.0, 11.0]])
        self.y = np.array([0, 0, 1, 1])

    def test_sse_recomputed(self) -> None:
        # cluster 0: mean (0, 0.5), SSE 0.5; cluster 1: mean (10, 10.5), SSE 0.5
        self.assertAlmostEqual(recompute_sse(self.X, self.y), 1.0)
        self.assertAlmostEqual(total_sum_of_squares(self.X), 201.0)
        self.assertAlmostEqual(total_sum_of_squares(self.X) - recompute_sse(self.X, self.y), 200.0)
        self.assertEqual(cluster_sizes(self.y, 3).tolist(), [2, 2, 0])

    def test_silhouette_range(self) -> None:
        score = silhouette_score(self.X, self.y)
        self.assertGreater(score, 0.9)
        self.assertLessEqual(score, 1.0)

    def test_agreement_invariance(self) -> None:
        relabeled = np.array([3, 3, 7, 7])
        self.assertEqual(adjusted_rand(self.y, relabeled), 1.0)
        self.assertEqual(normalized_mutual_information(self.y, relabeled), 1.0)
        self.assertEqual(adjusted_rand(self.y, np.array([0, 1, 0, 1])), adjusted_rand(self.y, np.array([5, 9, 5, 9])))
        np.testing.assert_array_equal(canonicalize_labels(np.array([7, 7, 3, 3, 9])), np.array([0, 0, 1, 1, 2]))

    def test_mean_pairwise_ari_subset(self) -> None:
        labels = [np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])]
        mean, sd, n = mean_pairwise_ari(labels)
        self.assertAlmostEqual(mean, 1.0)
        self.assertEqual(n, 1)
        mean2, _, n2 = mean_pairwise_ari(labels, [np.array([0, 1, 2]), np.array([1, 2, 3])])
        self.assertEqual(n2, 1)
        self.assertLessEqual(mean2, 1.0)


if __name__ == "__main__":
    unittest.main()
