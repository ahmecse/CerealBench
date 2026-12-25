#!/usr/bin/env bash
# Run the official GPU reference checks and package the results.
#
# Usage (from the CerealBench/ directory, inside tmux):
#   source ~/.venvs/cerealbench-gpu/bin/activate
#   export CUDA_VISIBLE_DEVICES=<free-gpu-index>
#   bash gpu/run_all_gpu.sh
#
# Environment overrides:
#   SEEDS="0 1 2"        seeds to run (default: 0 1 2 3 4)
#   OUT=/path/file.tgz   output archive path (default: $HOME/cerealbench_gpu_results_<stamp>.tar.gz)
set -u
cd "$(dirname "$0")/.." || exit 1

SEEDS="${SEEDS:-0 1 2 3 4}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$HOME/cerealbench_gpu_results_${STAMP}.tar.gz}"

mkdir -p results/gpu_logs results/gpu_omeans results/gpu_emeans

echo "=== GPU preflight ==="
python scripts/gpu_check.py 2>&1 | tee results/gpu_logs/gpu_check.log
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  echo "Preflight failed (exit $rc). Send results/gpu_logs/gpu_check.log." >&2
  exit "$rc"
fi

echo
echo "=== Official o-means GPU reference (seeds: $SEEDS) ==="
python scripts/run_gpu_omeans.py --seeds $SEEDS 2>&1 | tee results/gpu_logs/omeans_gpu.log
echo "o-means exit: ${PIPESTATUS[0]}"

echo
echo "=== Official FAISS e-means GPU reference (seeds: $SEEDS) ==="
python scripts/run_gpu_emeans.py --seeds $SEEDS 2>&1 | tee results/gpu_logs/emeans_gpu.log
echo "e-means exit: ${PIPESTATUS[0]}"

echo
echo "=== Environment capture ==="
nvidia-smi > results/gpu_logs/nvidia_smi.txt 2>&1 || true
python - <<'PY' > results/gpu_logs/environment.txt 2>&1
import sys, platform
import torch, triton, faiss
print(sys.version)
print(platform.platform())
print("torch", torch.__version__, "torch_cuda", torch.version.cuda,
      "cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu", p.name, "compute_capability", f"{p.major}.{p.minor}",
          "memory_GB", round(p.total_memory / 2**30, 2))
print("triton", triton.__version__)
print("faiss", faiss.__version__)
PY
python -m pip freeze > results/gpu_logs/pip_freeze.txt 2>&1 || true

echo
echo "=== Packaging ==="
tar -czf "$OUT" results/gpu_omeans results/gpu_emeans results/gpu_logs
echo "PACKAGED=$OUT"
ls -lh "$OUT"

echo
echo "Download this archive, then share it for the GPU report and paper update."
