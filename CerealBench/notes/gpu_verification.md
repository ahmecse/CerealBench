# GPU reference verification

Status: completed. Source archives: `cerealbench_gpu_results_20261225_230243.tar.gz`
and `CerealBench_GPU_Runned.zip`. Raw outputs are under `results/gpu_omeans/`,
`results/gpu_emeans/`, and `results/gpu_logs/`.

## Environment

| field | value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Ti, 8 GB |
| compute capability | 8.9 |
| platform | WSL2, Linux 6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| Python | 3.12.3 |
| PyTorch | 2.11.0+cu128 |
| CUDA runtime | 12.8 |
| Triton | 3.6.0 |
| FAISS | 1.16.1 |
| NVIDIA driver / CUDA UMD | 615.78.05 / 13.4 |
| data / settings | n=77, d=9, k=6, nepochs=5, seeds 0 1 2 3 4 |

The run used the Python 3.12 environment described in `gpu/requirements-gpu.txt`
with `torch==2.11.0+cu128` and the unmodified reference files. The RTX 4060 Ti
is the machine that produced these GPU numbers; the CPU benchmark was run on a
separate Windows host with no NVIDIA GPU.

## Results

Both GPU runs returned six non-empty clusters on every seed. All numbers below
are computed from the saved CSV rows.

| run | seed 0 SSE | seed 1 | seed 2 | seed 3 | seed 4 | mean SSE (SD) | mean silhouette (SD) | Ward-beating seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU o-means | 14.1641 | 14.1591 | 13.7296 | 13.3992 | 15.0210 | 14.095 (0.609) | 0.263 (0.041) | 0/5 |
| CPU port o-means, same seeds | 12.4855 | 14.2399 | 12.8149 | 16.3550 | 13.2822 | 13.835 (1.556) | 0.269 (0.068) | 0/5 |
| GPU e-means | 13.2036 | 12.8149 | 13.8085 | 13.2222 | 12.4565 | 13.101 (0.506) | 0.297 (0.016) | 1/5 |
| CPU port e-means, same seeds | 12.8183 | 12.4565 | 13.9450 | 12.5701 | 14.2168 | 13.201 (0.819) | 0.277 (0.050) | 1/5 |
| Ward | 12.7052 | 12.7052 | 12.7052 | 12.7052 | 12.7052 | 12.705 | 0.313 | - |

Reference 100-seed CPU means for context: o-means port 13.773 SSE and 0.267
silhouette; e-means 13.508 SSE and 0.286 silhouette.

The five-seed GPU check is descriptive. It is not an inferential comparison
and does not replace the 100-seed CPU benchmark. The two GPU implementations
also differ from the CPU port in RNG streams and FP16/FP32 accumulation order,
so exact per-seed agreement is not expected.

Recorded GPU wall-clock times: o-means median 0.023 s (range 0.022 to 3.043 s,
first call includes warm-up); e-means median 0.031 s (range 0.031 to 5.254 s).
At n=77 these timings are dominated by framework and launch overhead and are
not a throughput comparison with the CPU harness or with the large-k o-means
regime.

## Schedule fields observed

- o-means: batch_size 8, alpha0 0.280216, nlist 6, nprobe 6, total_steps 50,
  closing_mean last_pass, n_splits 0 on all five seeds.
- e-means: batch_size 1, alpha0 0.043096, total_steps 385, assignment backend
  triton, n_splits 7 to 12 per seed.

At k=6, nlist=nprobe=6, so every centroid is scored. This is an implementation
consistency check, not a test of the large-k speed claim.

## FAISS compatibility note

The pinned o-means reference imports `_SPLIT_EPSILON` from
`faiss.contrib.e_means.base`. FAISS 1.16.1 no longer exports that constant.
For this run, the pinned value `1e-4` from owlgebra-ai/faiss commit
`9ecbf0c2a2f4ca7a771b552badc145584b09e1a6` was restored in the process before
importing `Omeans`. The reference source files were not modified. The current
`scripts/run_gpu_omeans.py` applies this compatibility shim automatically and
prints a note when it restores the value.

## Files

- `results/gpu_omeans/omeans_gpu_runs.csv` and `omeans_gpu_manifest.json`
- `results/gpu_emeans/emeans_gpu_runs.csv` and `emeans_gpu_manifest.json`
- `results/gpu_logs/` (environment, nvidia-smi, pip freeze, preflight, run logs)
- `results/gpu_summary.json` (machine-readable summary)
- `results/gpu_comparison.csv` (per-seed GPU and CPU values)
