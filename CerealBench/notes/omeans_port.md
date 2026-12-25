# o-means CPU port (`OmeansCPU`): scope, deviations, and validation

Reference: `owlgebra-ai/faiss`, `contrib/o_means`, commit
`9ecbf0c2a2f4ca7a771b552badc145584b09e1a6` (MIT). Vendored under
`vendor/faiss-omeans/contrib/o_means/`.

## Why a port was necessary

The reference `Omeans.train` requires a float32 CUDA tensor; training uses
Triton kernels (`triton_kernels.py`, `triton_two_level.py`) for cell building,
two-level assignment, EMA updates, and splits. This host has no NVIDIA GPU,
so the reference trainer cannot be executed. The experiment plan in
`source/main.tex` asked for a FAISS-based o-means configuration. We did not
substitute a different algorithm or present a GPU timing that was not run.

## The benchmark regime is exact

For `n=77, d=9, k=6`, the reference schedule functions at commit `9ecbf0c`
give:

- `nlist = min(num_cells(6), k) = min(16, 6) = 6`
- `nprobe = min(num_probes(9, 6), nlist) = min(16, 6) = 6`

Every centroid belongs to a coarse cell and every cell is probed, so each
row is scored against all six centroids. The reference's two-level search is
therefore exact and mathematically equivalent to dense assignment at this
setting. The port keeps the cell building/permutation because it changes the
order in which dead slots are revived, but implements the search densely.

`OmeansCPU.train` raises `NotImplementedError` when `nprobe < nlist`; it does
not silently approximate.

## Resolved default recipe at n=77, d=9, k=6

| quantity | value |
|---|---|
| batch law (`auto`, n <= 2e6) | throughput |
| batch size B | 8 |
| initial EMA step alpha0 | 0.28021592199107104 |
| cosine floor | 0.1 * alpha0 |
| epochs | 5 |
| per-epoch batches | 9 of 8 rows + 1 of 5 rows |
| total updates | 50 |
| nlist / nprobe | 6 / 6 |
| revival rule | mass-based, tau=0.1, check every 5 updates |
| closing mean | last-pass mean (nepochs >= 2) |
| first-point mass | 2^-16 |

For comparison, the installed FAISS 1.16.1 `NumpyEmeans` default at this
`d` resolves the quality law: B=1, alpha0=0.04309639, 385 updates, and uses
cost-based revival. This schedule difference is the subject of the paper's
2x2 ablation.

## What is reproduced

- exact `make_schedule` arithmetic from `contrib/o_means/schedule.py`:
  batch/step scaling-law constants, nearest-power-of-two rounding and caps,
  cosine schedule, epoch row counts, revival cadence, recency closing rule;
- per-epoch permutations from `_epoch_seed(seed, epoch)`;
- initial usage `2**-16`, EMA of centroid sums/counts, cosine step schedule;
- FP16 assignment with power-of-two scaling (`scale_exponent`) and FP32
  accumulation (`cn - 2 x.c`, lower-is-better, ties to lowest index);
- exact int64 fixed-point batch sums in units of `2**-24`, reset after each
  update; closing statistics are accumulated from the same batch sums;
- split revival: threshold `tau * mean(usage)`, Gumbel-top-m donor draw,
  dead slots in ascending table order, donor/child alternating relative
  perturbation `eps = 1e-4`, usage shared 50/50, optional recency closing
  mass shared 50/50, and the FP16 first-coordinate nudge when both copies
  round to the same row;
- recency-weighted closing for `nepochs < 2` (weights
  `exp(-(rows_after)/n)`) and last-pass closing otherwise;
- cell build/rebuild cadence and stable table permutation, with table slots
  mapped back to initial-centroid indices for returned labels/centroids;
- returned `assign` search in FP16 with FP32 squared distances, matching
  the reference's `assign` semantics.

## Documented deviations

1. **No CUDA/Triton.** Dense NumPy scoring is used. Triton accumulation
   order is not reproduced; timings are port timings only.
2. **RNG.** NumPy `RandomState` replaces PyTorch's CPU generator for the
   default initialization fallback, per-epoch shuffles, split Gumbel draws,
   and the first cell build. The seed derivation and distributions match,
   but sequences are not bitwise identical to the CUDA reference.
3. **No approximate-search path.** The port refuses `nprobe < nlist` rather
   than implementing the general two-level index. It is intended for the
   exact-assignment regime, which includes the benchmark and the k-sweep.
4. **Public API.** `OmeansCPU` exposes `train`, `assign`, `recipe`,
   `centroids`, `assignments`, `n_splits` for the harness; it is not a
   general drop-in for `faiss.contrib.o_means.Omeans`.

## Validation evidence

- `tests/test_omeans_cpu.py::TestSchedule::test_parity_with_reference_schedule`
  loads the vendored reference `schedule.py` and compares all schedule fields
  and per-step alpha/check/omega values for T in {1,2,5,10,20}. They match.
- The port is deterministic for a fixed data matrix, initial centres, and
  seed.
- Dense scoring argmins equal brute-force squared-distance argmins on FP16
  operands.
- Matched-schedule audit (`nepochs=5`, `batch_law="throughput"`, shared
  initial centres, same shuffle seeds): among runs where neither e-means nor
  o-means revived any cluster, 13 of 15 produced identical SSE to machine
  precision. The two exceptions are FP16 assignment boundary flips, which
  are expected because the reference o-means searches in FP16 while
  `NumpyEmeans` uses FP32. This is strong evidence that the EMA/fixed-point
  machinery is faithful in the dense limit.
- Reproduction: `python -m unittest discover -s tests -p "test_omeans_cpu.py" -v`
  (use the pinned `.venv`). The paper's `o-means^\dagger` results all refer
  to this port.

## Running the GPU reference on your machine

The unmodified official o-means CUDA/Triton package is vendored at
`gpu/o_means_ref/` with its MIT license and pinned hashes (`gpu/REFERENCE.md`).
`scripts/gpu_check.py`, `scripts/run_gpu_omeans.py`, and
`scripts/run_gpu_emeans.py` provide a preflighted GPU check on the same
77x9 data and shared initial centres (see `gpu/README.md`). The scripts were
not executed on the CPU-only host used for the paper; they require NVIDIA
compute capability >= 8.0, CUDA PyTorch, and Triton (Linux/WSL2 recommended).
They write to `results/gpu_omeans/` and `results/gpu_emeans/` and do not
overwrite the CPU-port results. At k=6 o-means' search is exact, so a GPU run
checks implementation/consistency rather than the large-k speedup claim.

## Files

- Implementation: `src/cerealbench/omeans_cpu.py`
- Tests: `tests/test_omeans_cpu.py`
- Results that use it: `results/main_median.csv`,
  `results/schedule_ablation.csv`, `results/epoch_budget.csv`,
  `results/k_sensitivity.csv`, `results/subsample_labels.npz`,
  `results/runtime.csv` (port timings only).
