# Optional GPU reference runs (o-means + e-means)

> **Status: GPU verification completed (2026-12-25).**
> Official o-means (CUDA/Triton) and FAISS GPU e-means were run on five shared
> seeds (0 to 4) on an NVIDIA GeForce RTX 4060 Ti, 8 GB, under WSL2 with
> Python 3.12.3, PyTorch 2.11.0+cu128, CUDA 12.8, Triton 3.6.0, and
> faiss-cpu 1.16.1. All ten runs returned six non-empty clusters.
> See `../notes/gpu_verification.md` and `../results/gpu_*`.

The paper's *primary* CerealBench results were produced on CPU: FAISS
`NumpyEmeans` for e-means and an audited NumPy port for o-means
(see `../notes/omeans_port.md`).  This directory adds the **unmodified
official GPU implementations** so that you can run the reference trainers on
an NVIDIA GPU and check them directly.

## What is here

- `o_means_ref/`: the reference o-means GPU trainer from
  [`owlgebra-ai/faiss/contrib/o_means`](https://github.com/owlgebra-ai/faiss/tree/main/contrib/o_means),
  commit `9ecbf0c2a2f4ca7a771b552badc145584b09e1a6`, plus its original MIT
  `LICENSE` and README.  The `.py` files are byte-for-byte copies of that
  commit; only the directory name changes.  See `REFERENCE.md` for hashes.
- `requirements-gpu.txt`: the CPU/utility packages needed alongside CUDA
  PyTorch and Triton.
- `requirements-py310.txt`: a Python 3.10/3.11-compatible fallback pin set
  paired with `torch==2.6.0+cu124` (for servers that do not provide Python 3.12).
- `setup_gpu_env.sh`: creates `~/.venvs/cerealbench-gpu`, chooses a compatible
  PyTorch/Triton stack, and verifies CUDA.
- `run_all_gpu.sh`: runs preflight, both GPU references (seeds 0–4), captures
  the environment, and packages the results.
- `../scripts/run_gpu_omeans.py`: runs the official `Omeans` trainer on the
  77×9 CerealBench matrix with the same shared initial centres as the paper.
- `../scripts/run_gpu_emeans.py`: runs the official FAISS `Emeans` CUDA path
  on the same data and initial centres.
- `../scripts/gpu_check.py`: preflight for CUDA, PyTorch, Triton, GPU
  compute capability, and FAISS.
- `../results/gpu_omeans/`, `../results/gpu_emeans/`, `../results/gpu_logs/` -
  raw CSV rows, manifests, environment, and logs from the completed run.
- `../notes/gpu_verification.md`: environment, results, same-seed CPU
  comparison, schedule fields, and limits.

## Requirements

o-means reference documentation: CUDA-enabled PyTorch and Triton on an NVIDIA
GPU with compute capability **8.0 or newer** (Ampere, Ada, Hopper, Blackwell).
The reference o-means code is GPU-only: it checks that the input is a float32
CUDA tensor and its search kernels are Triton kernels.  It cannot be run on a
CPU or in the CPU-only environment used for the paper.

**Linux or WSL2 is strongly recommended.** CUDA PyTorch Linux wheels ship
Triton; native Windows PyTorch builds may not provide Triton, in which case
the preflight will say so explicitly.  If you use Windows, run this folder
inside WSL2 with NVIDIA CUDA support, or use a Linux GPU machine/Colab-like
environment.

Check your NVIDIA driver first:

```bash
nvidia-smi
```

### Fast path (recommended)

From the `CerealBench/` directory, inside `tmux`, run:

```bash
bash gpu/setup_gpu_env.sh          # creates ~/.venvs/cerealbench-gpu
source ~/.venvs/cerealbench-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=2      # choose a GPU that is free at run time
bash gpu/run_all_gpu.sh
```

`setup_gpu_env.sh` picks the first available of `python3.12`, `python3.11`, or
`python3`. On Python 3.12+ it installs `requirements-gpu.txt` + PyTorch from
the cu128 index. On Python 3.10/3.11 (for example a server with only Python
3.10) it installs `requirements-py310.txt` + `torch==2.6.0+cu124`; that stack
is known to work with the RTX 4090 (Ada, compute capability 8.9). Do not use
the Python 3.12 pins on Python 3.10: `numpy==2.5.5`, `scipy==1.18.1`,
`pandas==3.1.2`, and `scikit-learn==1.8.0` require newer Python versions.

`run_all_gpu.sh` stops before running anything if `gpu_check.py` fails, saves
logs under `results/gpu_logs/`, and writes
`$HOME/cerealbench_gpu_results_<timestamp>.tar.gz` containing both runs and
the environment capture.

### Manual setup

In a fresh environment (from the `CerealBench/` directory):

```bash
python -m venv .venv-gpu
source .venv-gpu/bin/activate              # Windows: .venv-gpu\Scripts\activate
pip install -r gpu/requirements-gpu.txt

# Install the CUDA PyTorch build matching your driver/CUDA (example: CUDA 12.8)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Triton is normally already installed by the Linux CUDA wheel. If not:
# pip install triton

python scripts/gpu_check.py
```

For a Python 3.10/3.11 host, replace the requirements line with:

```bash
pip install -r gpu/requirements-py310.txt
pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
```

`gpu_check.py` must print `GPU stack is ready` before the run scripts will
start.  If it reports a missing component, follow its message; on CPU-only
machines it exits with code 2 and explains why.

## FAISS 1.16.1 compatibility

The pinned o-means reference imports `_SPLIT_EPSILON` from
`faiss.contrib.e_means.base`. FAISS 1.16.1 no longer exports that constant.
`scripts/run_gpu_omeans.py` restores the pinned value `1e-4` from
`owlgebra-ai/faiss` commit `9ecbf0c` before importing `Omeans` and prints a
compatibility note. The vendored reference source files are unchanged. This
shim was used for the reported GPU run.

> PyTorch CUDA index URLs change over time. Pick the current wheel index from
> <https://pytorch.org/get-started/locally/> for your CUDA/driver version.

## Run the GPU checks

Always run from `CerealBench/` so the relative `gpu/` and `src/` imports resolve:

```bash
# 1) Preflight only
python scripts/gpu_check.py

# 2) Official o-means (CUDA + Triton) on the 77 cereals, seeds 0,1,2
python scripts/run_gpu_omeans.py --seeds 0 1 2

# 3) Official FAISS e-means GPU path on the same seeds
python scripts/run_gpu_emeans.py --seeds 0 1 2

# Optional: more seeds / different budget
python scripts/run_gpu_omeans.py --seeds 0 1 2 3 4 --nepochs 5
```

Outputs go to `results/gpu_omeans/` and `results/gpu_emeans/` by default:
one CSV per seed with SSE, silhouette, cluster sizes, resolved recipe,
backend, and wall-clock time, plus a manifest with GPU/torch/triton versions
and the reference commit.  These directories are git-ignored so that local GPU
runs do not overwrite the shipped CPU results.  Use `--out` to choose another
location.

## What to expect at k=6

The benchmark fixes `k=6`.  The reference o-means schedule at `n=77, d=9,
k=6` resolves:

| field | value |
|---|---|
| batch law | throughput (auto, n ≤ 2M) |
| batch size B | 8 |
| initial step α0 | 0.2802159 |
| updates | 50 |
| nlist / nprobe | 6 / 6 |
| revival | mass-based, τ=0.1 |
| closing mean | last-pass mean (T≥2) |

Because `nlist == nprobe == 6`, every coarse cell, and therefore every
centroid, is scored.  o-means' two-level search is exact at this `k`; there
is no approximate-search speedup to measure on this benchmark.  The GPU
scripts therefore verify the **reference implementation on the same data**,
not the large-`k` throughput claim from the o-means report.  For a large-`k`
GPU stress test, raise `k` in the scripts (and use a larger `n`); the paper's
claims are limited to the pre-specified `k=6` setting.

## Completed run (seeds 0 to 4)

| method | mean SSE (SD) | mean silhouette (SD) | seed SSE range | six clusters |
|---|---:|---:|---|---|
| GPU o-means | 14.095 (0.609) | 0.263 (0.041) | 13.399 to 15.021 | 5/5 |
| CPU port o-means, same seeds | 13.835 (1.556) | 0.269 (0.068) | 12.486 to 16.355 | 5/5 |
| GPU e-means | 13.101 (0.506) | 0.297 (0.016) | 12.457 to 13.809 | 5/5 |
| CPU port e-means, same seeds | 13.201 (0.819) | 0.277 (0.050) | 12.457 to 14.217 | 5/5 |

Ward's SSE is 12.705 for every seed. The GPU o-means run beat Ward on 0/5
seeds; GPU e-means beat Ward on 1/5. These are descriptive five-seed results,
not an inferential comparison. The GPU environment and per-seed values are in
`../notes/gpu_verification.md` and `../results/gpu_summary.json`.

The official GPU o-means trainer uses its own Torch/Hopper kernels and seed
streams, so GPU runs need not be bitwise identical to the CPU port; they
should produce similar SSE/silhouette and the same six-cluster structure on
the same shared initial centres.  At `k=6`, the GPU trainer's two-level search
is exact, so any 0.01%-level differences come from FP16/FP32 accumulation and
RNG/order effects, not approximate assignment.

## Reference implementation and attribution

- e-means paper: <https://arxiv.org/abs/2611.09501>
- e-means code: <https://github.com/facebookresearch/faiss/tree/main/contrib/e_means>
- e-means project page: <https://e-means.github.io/>
- o-means code (pinned): <https://github.com/owlgebra-ai/faiss/tree/9ecbf0c2a2f4ca7a771b552badc145584b09e1a6/contrib/o_means>
- o-means README: <https://github.com/owlgebra-ai/faiss/blob/main/contrib/o_means/README.md>

The o-means files remain under the upstream MIT license (see
`o_means_ref/LICENSE`).  The paper's o-means$^\dagger$ results remain those of
the CPU port; the GPU scripts are an independent reference check.
