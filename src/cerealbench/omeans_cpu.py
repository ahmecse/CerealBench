"""CPU port of the o-means reference implementation for exact-assignment regimes.

Reference: ``owlgebra-ai/faiss``, ``contrib/o_means`` at commit
``9ecbf0c2a2f4ca7a771b552badc145584b09e1a6`` (MIT).  The reference trainer is
CUDA/Triton-only.  This module reimplements its training loop in NumPy so
that the tiny CerealBench regime (n=77, d=9, k=6) can be run on a CPU-only
machine.  It is *not* a general drop-in replacement for :class:`Omeans`:

* The reference's two-level search is replaced by exact dense assignment.
  This is equivalent to the reference at the benchmark setting because the
  reference schedule sets ``nlist = min(num_cells(k), k) = 6`` and
  ``nprobe = min(num_probes(d, k), nlist) = 6``: every coarse cell is probed,
  so every centroid is scored.  The port refuses settings with
  ``nprobe < nlist`` rather than silently changing the algorithm.
* Cheap-cell rebuilds are still emulated because they permute the centroid
  table, which affects the order in which dead slots are revived.  There is
  no Triton search, no CUDA, and no FP16 tensor cores.
* NumPy PCG64 streams replace PyTorch's CPU generator for epoch shuffles,
  split Gumbel draws, and the first cell build.  Runs are deterministic for a
  seed, but not bitwise identical to the CUDA reference.
* The training-loop mathematics follows the reference: the same batch/step
  laws at commit 9ecbf0c, cosine EMA schedule, exact fixed-point batch sums,
  FP16 assignment, power-of-two scaling, split revival, and closing means
  (including the recency-weighted mean below two epochs).

For ``k=6`` the port's default recipe is B=8, alpha0=0.280216, 50 updates in
five epochs, nlist=nprobe=6.  The implementation supports ``nprobe == nlist``
(exact coverage), which in this reference covers k up to 2048 for these
settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# Constants copied from faiss.contrib.e_means.base in the o-means fork
# (commit 9ecbf0c) and faiss-cpu 1.16.1.
_CHECK_UNUSED_EVERY = 5
_INIT_USAGE = 2.0**-16
_SPLIT_EPSILON = 1e-4
_UNUSED_THRESHOLD = 0.1
_ALPHA_MIN_FACTOR = 0.1
_BATCH_LAWS = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}
_ALPHA_LAW = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057)
_FP16_SUM_SCALE = 2.0**24
_RECENCY_CLOSE_BELOW = 2.0
_THROUGHPUT_MAX_N = 2 * 10**6
_CAST_LO, _CAST_HI = 2.0**-8, 2.0**15


def _round_power_of_two(value: float) -> int:
    if value <= 1:
        return 1
    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if value / low < high / value else high


def _step_law(n: int, k: int, nepochs: float, batch_size: int) -> float:
    coefficient, k_exp, batch_exp, n_exp, iter_exp = _ALPHA_LAW
    alpha0 = (
        coefficient
        * k**k_exp
        * batch_size**batch_exp
        * n**n_exp
        * nepochs**iter_exp
    )
    return min(max(alpha0, 1e-4), 1.0)


def _resolve_recipe(
    n: int, k: int, nepochs: float, batch_law: str
) -> tuple[int, float]:
    coefficient, k_exp, n_exp, iter_exp = _BATCH_LAWS[batch_law]
    raw_batch = coefficient * k**k_exp * n**n_exp * nepochs**iter_exp
    batch = _round_power_of_two(raw_batch)
    if batch_law == "throughput":
        batch = min(batch, _round_power_of_two(n / 2))
    else:
        batch = min(batch, n // 2)
    batch = max(1, min(batch, n))
    return batch, _step_law(n, k, nepochs, batch)


def _epoch_rows(n: int, nepochs: float) -> tuple[int, ...]:
    whole = math.floor(nepochs)
    remainder = int(round((nepochs - whole) * n))
    if whole == 0:
        return (remainder,)
    return tuple([n] * (whole - 1) + ([remainder] if remainder else []) + [n])


def _epoch_seed(seed: int, iteration: int) -> int:
    s = (int(seed) * 1000003 + int(iteration)) % 2**32
    if s == int(seed) % 2**32:
        s = (s + 0x9E3779B9) % 2**32
    return s


def _scheduled_alpha(alpha0: float, step: int, total_steps: int) -> float:
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return alpha0 * (_ALPHA_MIN_FACTOR + (1.0 - _ALPHA_MIN_FACTOR) * cosine)


def num_cells(k: int) -> int:
    return max(16, -(-(k // 128) // 16) * 16)


def num_probes(d: int, k: int) -> int:
    if k > 16384:
        return 24
    return 12 if d >= 512 else 16


@dataclass(frozen=True)
class Step:
    epoch: int
    b0: int
    b1: int
    alpha: float
    check: bool
    omega: float | None


@dataclass(frozen=True)
class Schedule:
    n: int
    d: int
    k: int
    nepochs: float
    batch_law: str
    batch_size: int
    alpha0: float
    epoch_rows: tuple[int, ...]
    steps: tuple[Step, ...]
    unused_threshold: float
    recency_close: bool
    nlist: int
    nprobe: int
    rebuild_every: int


def make_schedule(
    n: int,
    d: int,
    k: int,
    nepochs: float = 5,
    batch_law: str = "auto",
    nlist: int | None = None,
    nprobe: int | None = None,
) -> Schedule:
    """Reproduce ``contrib.o_means.schedule.make_schedule`` at 9ecbf0c."""
    nepochs = float(nepochs)
    if not nepochs > 0:
        raise ValueError("nepochs must be > 0")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k} for n={n}")
    if batch_law == "auto":
        law = "throughput" if n <= _THROUGHPUT_MAX_N else "quality"
    elif batch_law in ("throughput", "quality"):
        law = batch_law
    else:
        raise ValueError('batch_law must be "auto", "throughput" or "quality"')
    batch, alpha0 = _resolve_recipe(n, k, max(nepochs, 1.0), law)
    rows = _epoch_rows(n, nepochs)
    tau = 0.0 if d <= 2 else _UNUSED_THRESHOLD
    recency = nepochs < _RECENCY_CLOSE_BELOW
    if nlist is None:
        nlist = min(num_cells(k), k)
    if not 1 <= nlist <= k:
        raise ValueError("nlist must be between 1 and k")
    if nprobe is None:
        nprobe = min(num_probes(d, k), nlist)
    if not 1 <= nprobe <= nlist:
        raise ValueError("nprobe must be between 1 and nlist")
    steps_per_pass = -(-n // batch)
    rebuild_every = max(_CHECK_UNUSED_EVERY, -(-steps_per_pass // 2))
    total_steps = sum(-(-r // batch) for r in rows)
    total_rows = sum(rows)
    last = len(rows) - 1
    steps: list[Step] = []
    t = 0
    done = 0
    for epoch, epoch_rows in enumerate(rows):
        for b0 in range(0, epoch_rows, batch):
            b1 = min(b0 + batch, epoch_rows)
            done += b1 - b0
            if recency:
                omega = math.exp(-((total_rows - done) / n))
            else:
                omega = 1.0 if epoch == last else None
            steps.append(
                Step(
                    epoch=epoch,
                    b0=b0,
                    b1=b1,
                    alpha=_scheduled_alpha(alpha0, t, total_steps),
                    check=tau > 0 and (t + 1) % _CHECK_UNUSED_EVERY == 0,
                    omega=omega,
                )
            )
            t += 1
    return Schedule(
        n=n,
        d=d,
        k=k,
        nepochs=nepochs,
        batch_law=law,
        batch_size=batch,
        alpha0=alpha0,
        epoch_rows=rows,
        steps=tuple(steps),
        unused_threshold=tau,
        recency_close=recency,
        nlist=nlist,
        nprobe=nprobe,
        rebuild_every=rebuild_every,
    )


def _scale_exponent(max_abs: float) -> int:
    m = float(max_abs)
    if not math.isfinite(m) or m == 0 or _CAST_LO <= m <= _CAST_HI:
        return 0
    return 7 - math.frexp(m)[1]


def _cast_rows(x: np.ndarray, exponent: int) -> np.ndarray:
    scaled = np.asarray(x, dtype=np.float32)
    if exponent:
        scaled = scaled * np.float32(2.0**exponent)
    return np.ascontiguousarray(scaled, dtype=np.float16)


def _score_rows(
    x16: np.ndarray, c16: np.ndarray, cn: np.ndarray
) -> np.ndarray:
    """FP32 score ``||c||^2 - 2 x.c`` from FP16 operands; lower is better."""
    dots = x16.astype(np.float32) @ c16.astype(np.float32).T
    return cn.astype(np.float32)[None, :] - np.float32(2.0) * dots


def _f16_one_step_toward_magnitude(h: np.float16) -> np.float16:
    """Move a finite FP16 value one representable step away from zero."""
    bits = int(np.asarray(h, dtype=np.float16).view(np.uint16))
    sign = bits & 0x8000
    mag = bits & 0x7FFF
    if mag == 0:
        moved = 0x0001 | sign
    elif sign:
        moved = bits - 1 if mag > 0 else bits
    else:
        moved = bits + 1
    if (moved & 0x7FFF) >= 0x7C00:  # overflow: step inward instead
        moved = bits - 1 if not sign else bits + 1
    return np.asarray(moved, dtype=np.uint16).view(np.float16)


def _build_cells(
    C: np.ndarray, g: np.ndarray, iters: int
) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd refinement of coarse cells over centroids; returns (order, g).

    Matches ``triton_two_level.build_cells`` for the returned order and cell
    centres.  Tie-breaking in the argmin is to the lowest cell index.
    """
    G, d = g.shape
    g = g.astype(np.float32, copy=True)
    for _ in range(iters):
        scores = np.sum(g * g, axis=1)[None, :] - np.float32(2.0) * (C @ g.T)
        assign = np.argmin(scores, axis=1)
        sums = np.zeros((G, d), dtype=np.float32)
        np.add.at(sums, assign, C)
        counts = np.bincount(assign, minlength=G).astype(np.float32)
        g = np.where(
            (counts > 0)[:, None],
            sums / np.maximum(counts, 1.0)[:, None],
            g,
        ).astype(np.float32)
    scores = np.sum(g * g, axis=1)[None, :] - np.float32(2.0) * (C @ g.T)
    assign = np.argmin(scores, axis=1)
    order = np.argsort(assign, kind="stable").astype(np.int64)
    return order, g


class OmeansCPU:
    """NumPy implementation of o-means for exact (all-cells-probed) settings."""

    def __init__(
        self,
        d: int,
        k: int,
        nepochs: float = 5,
        batch_law: str = "auto",
        seed: int = 1234,
        *,
        nlist: int | None = None,
        nprobe: int | None = None,
    ) -> None:
        self.d = int(d)
        self.k = int(k)
        self.nepochs = float(nepochs)
        self.batch_law = batch_law
        self.seed = int(seed)
        self.nlist = nlist
        self.nprobe = nprobe
        self.centroids: np.ndarray | None = None
        self.assignments: np.ndarray | None = None
        self.recipe: dict[str, Any] | None = None
        self.n_splits = 0
        self._fitted = False

    # ------------------------------------------------------------------ train
    def train(
        self, x: np.ndarray, init_centroids: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._fitted:
            raise RuntimeError("create a new OmeansCPU object for another run")
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError(f"expected shape (n, {self.d}), got {x.shape}")
        n, d = x.shape
        k = self.k
        sched = make_schedule(
            n,
            d,
            k,
            self.nepochs,
            self.batch_law,
            self.nlist,
            self.nprobe,
        )
        if sched.nprobe != sched.nlist:
            raise NotImplementedError(
                "OmeansCPU implements only exact-assignment settings where every "
                f"coarse cell is probed (nprobe == nlist). Got nlist={sched.nlist}, "
                f"nprobe={sched.nprobe}; use the CUDA reference for approximate search."
            )
        if init_centroids is None:
            # The reference uses torch.randperm with a CPU generator here.
            # NumPy's RandomState is a documented RNG deviation (same uniform
            # distribution over row subsets; not bitwise identical).
            init = x[np.random.RandomState(self.seed).permutation(n)[:k]].copy()
        else:
            init = np.asarray(init_centroids, dtype=np.float32)
            if init.shape != (k, d):
                raise ValueError(f"init_centroids must have shape ({k}, {d})")
            init = init.copy()

        self._state = _Training(x, init, sched, self.seed)
        self.centroids, self.assignments = self._state.train()
        self.recipe = {
            "batch_law": sched.batch_law,
            "batch_size": sched.batch_size,
            "alpha0": sched.alpha0,
            "nepochs": sched.nepochs,
            "epoch_rows": list(sched.epoch_rows),
            "total_steps": len(sched.steps),
            "unused_threshold": sched.unused_threshold,
            "nlist": sched.nlist,
            "nprobe": sched.nprobe,
            "rebuild_every": sched.rebuild_every,
            "closing_mean": (
                "recency_weighted" if sched.recency_close else "last_pass"
            ),
            "scale_exponent": self._state.e,
            "assignment": "exact_dense_cpu",
            "rng": "numpy_randomstate",
        }
        self.n_splits = self._state.n_splits
        self._fitted = True
        return self.centroids, self.assignments

    # ----------------------------------------------------------------- assign
    def assign(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest-centroid search in FP16 as in the reference, FP32 distances."""
        if not self._fitted or self.centroids is None:
            raise RuntimeError("train the model before calling assign")
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError(f"expected shape (n, {self.d}), got {x.shape}")
        n = len(x)
        distances = np.empty(n, dtype=np.float32)
        labels = np.empty(n, dtype=np.int64)
        C = self.centroids.astype(np.float32)
        for b0 in range(0, n, 65536):
            rows = x[b0 : b0 + 65536]
            e = _scale_exponent(float(np.max(np.abs(rows))) if len(rows) else 0.0)
            c_scaled = C * np.float32(2.0**e) if e else C
            c16 = np.ascontiguousarray(c_scaled, dtype=np.float16)
            cn = np.sum(c16.astype(np.float32) ** 2, axis=1, dtype=np.float32)
            x16 = _cast_rows(rows, e)
            lab = np.argmin(_score_rows(x16, c16, cn), axis=1).astype(np.int64)
            labels[b0 : b0 + len(rows)] = lab
            distances[b0 : b0 + len(rows)] = np.sum(
                np.square(rows - C[lab]), axis=1, dtype=np.float32
            )
        return distances, labels


class _Training:
    """State and loop of one o-means run, mirroring o_means._Training."""

    def __init__(
        self, x: np.ndarray, init: np.ndarray, sched: Schedule, seed: int
    ) -> None:
        self.sched = sched
        self.seed = int(seed)
        self.x = x
        n, d = x.shape
        k = sched.k
        self.n, self.d, self.k = n, d, k
        self.e = _scale_exponent(float(np.max(np.abs(x))))
        self.x16 = _cast_rows(x, self.e)
        self.C = np.zeros((k, d), dtype=np.float32)
        self.C[:k, :d] = init
        if self.e:
            self.C *= np.float32(2.0**self.e)
        self.c16 = np.ascontiguousarray(self.C, dtype=np.float16)
        self.cn = np.sum(self.c16.astype(np.float32) ** 2, axis=1, dtype=np.float32)
        self.usage = np.full(k, _INIT_USAGE, dtype=np.float32)
        self.sums = np.zeros((k, d), dtype=np.int64)
        self.cnt = np.zeros(k, dtype=np.int32)
        self.recency = sched.recency_close
        self.close_sums = np.zeros(
            (k, d), dtype=np.float32 if self.recency else np.int64
        )
        self.close_cnt = np.zeros(k, dtype=np.float32 if self.recency else np.int32)
        self.ids = np.arange(k, dtype=np.int64)
        self.split_rng = np.random.RandomState(self.seed)
        self.cell_rng = np.random.RandomState((self.seed * 7919 + 17) % 2**32)
        self.cells_g: np.ndarray | None = None
        self.n_splits = 0

    # ---------------------------------------------------------------- helpers
    def _rebuild_cells(self, first_pass: bool) -> None:
        G = self.sched.nlist
        if self.cells_g is None:
            iters = 4
            pick = self.cell_rng.permutation(self.k)[:G]
            g = self.C[pick].copy()
        else:
            iters = 0 if first_pass else 2
            g = self.cells_g.copy()
        order, g = _build_cells(self.C, g, iters)
        self.C = self.C[order]
        self.c16 = self.c16[order]
        self.cn = self.cn[order]
        self.usage = self.usage[order]
        self.close_sums = self.close_sums[order]
        self.close_cnt = self.close_cnt[order]
        self.ids = self.ids[order]
        self.cells_g = g

    def _revive(self) -> None:
        k = self.k
        u = self.usage[:k]
        thr = np.float32(np.sum(u, dtype=np.float32) * np.float32(self.sched.unused_threshold / k))
        dead = u < thr
        donors = (~dead) & (u > 0)
        uniform = self.split_rng.random_sample(k).astype(np.float32)
        r = np.maximum(uniform, np.float32(np.finfo(np.float32).tiny))
        with np.errstate(divide="ignore", invalid="ignore"):
            keys = np.where(
                donors,
                np.log(u.astype(np.float32)) - np.log(-np.log(r)),
                -np.inf,
            ).astype(np.float32)
        src = np.argsort(-keys, kind="stable").astype(np.int64)
        tgt = np.concatenate(
            [np.flatnonzero(dead), np.flatnonzero(~dead)]
        ).astype(np.int64)
        m = min(int(dead.sum()), int(donors.sum()))
        for i in range(m):
            self._apply_split(int(src[i]), int(tgt[i]))
            self.n_splits += 1

    def _apply_split(self, s: int, t: int) -> None:
        """Split donor row s into s (low) and dead row t (high), in place."""
        d = self.d
        col = np.arange(d)
        off = np.where(col % 2 == 0, _SPLIT_EPSILON, -_SPLIT_EPSILON).astype(np.float32)
        v = self.C[s].copy()
        lo = (v * (np.float32(1.0) - off)).astype(np.float32)
        hi = (v * (np.float32(1.0) + off)).astype(np.float32)
        hlo = lo.astype(np.float16)
        hhi = hi.astype(np.float16)
        if np.all(hlo == hhi):
            # Reference behavior: if the donor and child round to the same
            # FP16 row, step the child's first coordinate one FP16 ULP.
            nudged = _f16_one_step_toward_magnitude(hhi[0])
            hhi = hhi.copy()
            hhi[0] = nudged
            hi = hi.copy()
            hi[0] = np.float32(nudged)
            lo[0] = np.float32(hlo[0])
        self.C[s] = lo
        self.C[t] = hi
        self.c16[s] = hlo
        self.c16[t] = hhi
        self.cn[s] = np.sum(hlo.astype(np.float32) ** 2, dtype=np.float32)
        self.cn[t] = np.sum(hhi.astype(np.float32) ** 2, dtype=np.float32)
        half = np.float32(self.usage[s] * np.float32(0.5))
        self.usage[s] = half
        self.usage[t] = half
        if self.recency:
            hsl = self.close_sums[s] * np.float32(0.5)
            hcl = self.close_cnt[s] * np.float32(0.5)
            self.close_sums[s] = hsl
            self.close_sums[t] = hsl
            self.close_cnt[s] = hcl
            self.close_cnt[t] = hcl

    def _assign_batch(self, inds: np.ndarray) -> np.ndarray:
        rows16 = self.x16[inds]
        return np.argmin(_score_rows(rows16, self.c16, self.cn), axis=1).astype(np.int64)

    def _accumulate(self, rows16: np.ndarray, labels: np.ndarray) -> None:
        vals = (rows16.astype(np.float32) * np.float32(_FP16_SUM_SCALE)).astype(np.int64)
        for j in np.unique(labels):
            self.sums[j] += vals[labels == j].sum(axis=0, dtype=np.int64)
            self.cnt[j] += int((labels == j).sum())

    def _ema_update(self, alpha: float, omega: float | None) -> None:
        k, d = self.k, self.d
        alpha32 = np.float32(alpha)
        decay = np.float32(1.0) - alpha32
        touched = self.cnt > 0
        old = self.usage.copy()
        retained = old * decay
        count = self.cnt.astype(np.float32)
        step = alpha32 * count
        mass = retained + step
        w = step / mass
        close = omega is not None
        for j in np.flatnonzero(touched):
            sf = self.sums[j].astype(np.float32) * np.float32(1.0 / _FP16_SUM_SCALE)
            mean = sf / count[j]
            newc = self.C[j] + w[j] * (mean - self.C[j])
            self.C[j] = newc.astype(np.float32)
            h = np.asarray(newc, dtype=np.float16)
            self.c16[j] = h
            self.cn[j] = np.sum(h.astype(np.float32) ** 2, dtype=np.float32)
            if close:
                if self.recency:
                    self.close_sums[j] += np.float32(omega) * sf
                    self.close_cnt[j] += np.float32(omega) * count[j]
                else:
                    self.close_sums[j] += self.sums[j]
                    self.close_cnt[j] += self.cnt[j]
            self.sums[j] = 0
            self.cnt[j] = 0
        self.usage = np.where(touched, mass, retained).astype(np.float32)

    def _closing_mean(self) -> np.ndarray:
        k, d = self.k, self.d
        sums = self.close_sums.astype(np.float64)
        if self.recency:
            cnt = self.close_cnt.astype(np.float64)
            ok = cnt > 1e-3
            mean = (sums / np.where(ok, cnt, 1.0)[:, None]).astype(np.float32)
        else:
            cnt = self.close_cnt.astype(np.float64)
            ok = cnt > 0
            mean = (
                sums * (2.0**-24) / np.maximum(cnt, 1.0)[:, None]
            ).astype(np.float32)
        out = np.where(ok[:, None], mean, self.C[:k, :d]).astype(np.float32)
        if self.e:
            out = out * np.float32(2.0**-self.e)
        result = np.empty_like(out)
        result[self.ids] = out
        return result

    # ------------------------------------------------------------------ train
    def train(self) -> tuple[np.ndarray, np.ndarray]:
        sched = self.sched
        n = self.n
        k = self.k
        last_epoch = len(sched.epoch_rows) - 1
        labels_out = np.full(n, -1, dtype=np.int64)
        if sched.epoch_rows[-1] == n:
            labels_out.fill(-1)
        epoch = -1
        perm: np.ndarray | None = None
        rows_done = 0
        since_rebuild = 0
        for step in sched.steps:
            if step.epoch != epoch:
                epoch = step.epoch
                perm = np.random.RandomState(
                    _epoch_seed(self.seed, epoch)
                ).permutation(n)
            inds = perm[step.b0 : step.b1]
            first_pass = rows_done < n
            every = (
                _CHECK_UNUSED_EVERY
                if first_pass
                else sched.rebuild_every
            )
            if self.cells_g is None or since_rebuild >= every:
                self._rebuild_cells(first_pass)
                since_rebuild = 0
            since_rebuild += 1
            rows16 = self.x16[inds]
            labels = np.argmin(_score_rows(rows16, self.c16, self.cn), axis=1).astype(np.int64)
            if epoch == last_epoch:
                labels_out[perm[step.b0 : step.b1]] = self.ids[labels]
            rows_done += len(inds)
            self._accumulate(rows16, labels)
            self._ema_update(step.alpha, step.omega)
            if step.check:
                self._revive()
        return self._closing_mean(), labels_out
