# CerealBench GPU run: server quickstart

This bundle is self-contained: data, code, the unmodified official o-means
CUDA/Triton package, both GPU wrappers, environment setup, and result packaging.
It is designed for a Linux NVIDIA server.

> **Status: completed.** The reference run for this release used Python 3.12.3,
> PyTorch 2.11.0+cu128, CUDA 12.8, Triton 3.6.0, faiss-cpu 1.16.1, and an
> NVIDIA GeForce RTX 4060 Ti (8 GB) under WSL2. Results are in `results/gpu_*`
> and `notes/gpu_verification.md`. The commands below remain for a rerun on
> another compatible GPU.

## 1. Upload and unzip

From local Windows PowerShell (replace the local path if needed):

```powershell
scp -P 7002 "C:\Users\ahmec\Desktop\IELTS Vocabulary\CerealBench\CerealBench_GPU.zip" ahmed@8.152.222.100:/mnt/data1/users/ahmed/transfers/
```

On the server:

```bash
cd /mnt/data1/users/ahmed/transfers
unzip -o CerealBench_GPU.zip -d ~/CerealBench_gpu_run
cd ~/CerealBench_gpu_run/CerealBench
```

The archive root is `CerealBench/`, so the project directory is
`~/CerealBench_gpu_run/CerealBench`.

## 2. Start a persistent session

Use `tmux` so an SSH/network drop does not kill the install or the run:

```bash
tmux new -s cerealbench
```

Detach with **Ctrl+B**, then **D**. Reconnect and reattach with:

```bash
tmux attach -t cerealbench
```

## 3. Check the GPU and pick a free card

```bash
nvidia-smi
```

Use a GPU that is actually free. At the last inspection the InspurSvr1 host had
five RTX 4090s; GPU 2 was free while the others held other users' services:

```bash
export CUDA_VISIBLE_DEVICES=2   # change this if another GPU is free at run time
```

Never kill other users' processes. Compute capability must be **>= 8.0**
(RTX 4090 = 8.9) and the machine needs an NVIDIA driver with CUDA PyTorch support.

## 4. Create the environment and install

From `CerealBench/`:

```bash
bash gpu/setup_gpu_env.sh
source ~/.venvs/cerealbench-gpu/bin/activate
```

What the script does:

- chooses `python3.12`, `python3.11`, or `python3` (first available);
- creates `~/.venvs/cerealbench-gpu` (outside Git);
- on Python >= 3.12: installs `requirements-gpu.txt` + current PyTorch (cu128);
- on Python 3.10/3.11: installs `requirements-py310.txt` + `torch==2.6.0+cu124`;
- verifies `torch`, `triton`, and `faiss` imports/CUDA availability.

`uv` is used when available; plain `pip` inside the venv is the fallback. All
package caches stay under your home if `UV_CACHE_DIR`/`PIP_CACHE_DIR` are set.
If the server's Python is 3.10 and the default `uv` cache is not writable:

```bash
export UV_CACHE_DIR="$HOME/.cache/uv"
export PIP_CACHE_DIR="$HOME/.cache/pip"
```

The setup script sets these automatically if unset.

If you prefer to inspect before installing:

```bash
nvidia-smi
python3 --version
python3 -m pip --version
```

## 5. Run the checks

```bash
python scripts/gpu_check.py 2>&1 | tee results/gpu_logs/gpu_check.log
```

Wait for `GPU stack is ready`. Then:

```bash
bash gpu/run_all_gpu.sh
```

This runs, with seeds 0 1 2 3 4 by default:

1. `scripts/run_gpu_omeans.py`: unmodified official `Omeans` on the 77×9 data;
2. `scripts/run_gpu_emeans.py`: FAISS GPU e-means on the same data/seeds;
3. environment and `nvidia-smi` capture;
4. packaging into `$HOME/cerealbench_gpu_results_<timestamp>.tar.gz`.

Custom seeds: `SEEDS="0 1 2" bash gpu/run_all_gpu.sh`.

At k = 6 the o-means recipe is `nlist=nprobe=6`, `B=8`, `alpha0≈0.2802`,
`50` updates, last-pass closing; e-means' quality law is `B=1`, `alpha0≈0.0431`,
`385` updates. At this k o-means's search is exact; this is an implementation
check, not a large-k speed test.

## 6. Return the results

```bash
ls -lh "$HOME"/cerealbench_gpu_results_*.tar.gz
```

From local Windows PowerShell:

```powershell
scp -P 7002 "ahmed@8.152.222.100:/mnt/data1/users/ahmed/cerealbench_gpu_results_YYYYMMDD_HHMMSS.tar.gz" "C:\Users\ahmec\Desktop\IELTS Vocabulary\"
```

On a rerun, send the archive back for verification. The completed run is already
reported in `results/gpu_*`, `notes/gpu_verification.md`, the README, the paper,
and the project page. Do not delete an archive until a copy has been received.

## 7. If something fails

- **Preflight fails**: send `results/gpu_logs/gpu_check.log` and `nvidia-smi`.
- **CUDA unavailable / error 804**: the PyTorch build is incompatible with the
  GPU. Prefer the `torch==2.6.0+cu124` path on Python 3.10/3.11; do not use an
  old `llm-env` with a cu130 build.
- **Triton missing**: `pip install triton` inside the activated environment.
- **SSH drops**: reconnect and `tmux attach -t cerealbench`; the run continues
  inside tmux. Avoid running long installs in a bare SSH foreground shell.
- **Compatibility error involving `_SPLIT_EPSILON`**: the current
  `run_gpu_omeans.py` restores the pinned `1e-4` value from commit `9ecbf0c`
  before importing the reference. See `gpu/REFERENCE.md`.
