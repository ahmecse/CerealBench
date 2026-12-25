"""Validation tests for the CPU o-means port.

The reference training code needs CUDA/Triton; we can still compare our
schedule against the reference schedule module (which is pure Python) and
check the port against the e-means dense limit at matched schedules.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from cerealbench.data import prepare_data
from cerealbench.methods import K, make_shared_init
from cerealbench.metrics import recompute_sse
from cerealbench.omeans_cpu import (
    OmeansCPU,
    _score_rows,
    make_schedule,
    num_cells,
    num_probes,
)


def _load_reference_schedule():
    path = ROOT / "vendor" / "faiss-omeans" / "contrib" / "o_means" / "schedule.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("reference_omeans_schedule", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestSchedule(unittest.TestCase):
    def test_degenerate_two_level_at_k6(self) -> None:
        sched = make_schedule(77, 9, 6, 5)
        self.assertEqual(num_cells(6), 16)
        self.assertEqual(num_probes(9, 6), 16)
        self.assertEqual(sched.nlist, 6)
        self.assertEqual(sched.nprobe, 6)
        self.assertEqual(sched.batch_law, "throughput")
        self.assertEqual(sched.batch_size, 8)
        self.assertEqual(len(sched.steps), 50)
        self.assertAlmostEqual(sched.alpha0, 0.28021592199107104, places=12)
        self.assertEqual(sched.unused_threshold, 0.1)
        self.assertFalse(sched.recency_close)

    def test_parity_with_reference_schedule(self) -> None:
        ref = _load_reference_schedule()
        if ref is None:
            self.skipTest("reference o-means schedule source not vendored")
        for nepochs in (1, 2, 5, 10, 20):
            ours = make_schedule(77, 9, 6, nepochs)
            theirs = ref.make_schedule(77, 9, 6, nepochs, "auto", None, None)
            for field in (
                "batch_law",
                "batch_size",
                "alpha0",
                "epoch_rows",
                "unused_threshold",
                "recency_close",
                "nlist",
                "nprobe",
                "rebuild_every",
            ):
                self.assertEqual(getattr(ours, field), getattr(theirs, field), (nepochs, field))
            self.assertEqual(len(ours.steps), len(theirs.steps))
            for a, b in zip(ours.steps, theirs.steps):
                self.assertEqual((a.epoch, a.b0, a.b1, a.check, a.omega), (b.epoch, b.b0, b.b1, b.check, b.omega))
                self.assertAlmostEqual(a.alpha, b.alpha, places=14)


class TestDenseAssignment(unittest.TestCase):
    def test_score_argmin_equals_squared_distance(self) -> None:
        rng = np.random.RandomState(3)
        x = rng.rand(20, 9).astype(np.float32)
        c = rng.rand(6, 9).astype(np.float32)
        x16 = x.astype(np.float16)
        c16 = c.astype(np.float16)
        cn = np.sum(c16.astype(np.float32) ** 2, axis=1, dtype=np.float32)
        by_score = np.argmin(_score_rows(x16, c16, cn), axis=1)
        d2 = ((x16.astype(np.float32)[:, None, :] - c16.astype(np.float32)[None, :, :]) ** 2).sum(axis=2)
        by_distance = np.argmin(d2, axis=1)
        np.testing.assert_array_equal(by_score, by_distance)


class TestTrainingPort(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.X = prepare_data("median").X
        cls.init, _ = make_shared_init(cls.X, 0, K)

    def test_training_contract_and_determinism(self) -> None:
        m1 = OmeansCPU(9, 6, nepochs=5, seed=0)
        c1, l1 = m1.train(self.X, init_centroids=self.init)
        self.assertEqual(c1.shape, (6, 9))
        self.assertEqual(l1.shape, (77,))
        self.assertEqual(set(l1.tolist()), set(range(6)))
        self.assertEqual(m1.recipe["closing_mean"], "last_pass")
        self.assertEqual(m1.recipe["nlist"], 6)
        self.assertEqual(m1.recipe["nprobe"], 6)
        m2 = OmeansCPU(9, 6, nepochs=5, seed=0)
        c2, l2 = m2.train(self.X, init_centroids=self.init)
        np.testing.assert_array_equal(l1, l2)
        np.testing.assert_allclose(c1, c2, atol=0, rtol=0)

    def test_recency_budget_and_assign(self) -> None:
        m = OmeansCPU(9, 6, nepochs=1, seed=0)
        c, labels = m.train(self.X, init_centroids=self.init)
        self.assertEqual(c.shape, (6, 9))
        self.assertEqual(labels.shape, (77,))
        self.assertEqual(m.recipe["closing_mean"], "recency_weighted")
        distances, nearest = m.assign(self.X)
        self.assertEqual(distances.shape, (77,))
        self.assertEqual(nearest.shape, (77,))
        self.assertTrue(np.isfinite(distances).all())
        self.assertGreaterEqual(float(distances.min()), 0.0)

    def test_refuses_approximate_search(self) -> None:
        m = OmeansCPU(9, 6, nepochs=5, seed=0, nlist=4, nprobe=2)
        with self.assertRaises(NotImplementedError):
            m.train(self.X, init_centroids=self.init)

    def test_throughput_matches_dense_emeans_without_revival(self) -> None:
        """At matched schedules, dense limit agrees with reference e-means.

        When neither method revives a cluster, the two training loops are the
        same up to FP16 assignment rounding. Across 15 seeds we observed 13
        exact SSE ties; two runs differ at an FP16 tie boundary. This test
        guards against silent drift in the EMA/fixed-point implementation.
        """
        try:
            from faiss.contrib.e_means import NumpyEmeans
        except ImportError as exc:  # pragma: no cover
            self.skipTest(f"faiss not available: {exc}")
        ties = 0
        compared = 0
        for seed in range(100):
            init, _ = make_shared_init(self.X, seed, K)
            em = NumpyEmeans(9, 6, nepochs=5, batch_law="throughput", seed=seed)
            _, le = em.train(self.X, init_centroids=init)
            om = OmeansCPU(9, 6, nepochs=5, batch_law="throughput", seed=seed)
            _, lo = om.train(self.X, init_centroids=init)
            if em.n_splits == 0 and om.n_splits == 0:
                compared += 1
                if abs(recompute_sse(self.X, le) - recompute_sse(self.X, lo)) < 1e-5:
                    ties += 1
        self.assertGreaterEqual(compared, 10)
        self.assertGreaterEqual(ties, compared - 2)


if __name__ == "__main__":
    unittest.main()
