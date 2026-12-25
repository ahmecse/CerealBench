#!/usr/bin/env bash
# Create a project-local virtual environment for the optional GPU reference checks.
#
# Usage:
#   bash gpu/setup_gpu_env.sh [ENV_DIR]
#
# Defaults to ~/.venvs/cerealbench-gpu. The script picks the first available
# Python from {python3.12, python3.11, python3} unless PYTHON is set.
#
# - Python >= 3.12: requirements-gpu.txt + the current CUDA PyTorch (cu128 example)
# - Python 3.10/3.11: requirements-py310.txt + torch 2.6.0 from the cu124 index
#
# Run with `bash` (not `sh`). Re-running is safe: an existing environment is reused.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

ENV_DIR="${1:-$HOME/.venvs/cerealbench-gpu}"

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
else
  PY=""
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PY="$(command -v "$candidate")"
      break
    fi
  done
fi

if [ -z "$PY" ]; then
  echo "No python3 interpreter found. Install Python 3.10+ first." >&2
  exit 1
fi

PYVER="$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "Using $PY (Python $PYVER)"
echo "Environment directory: $ENV_DIR"

if [ ! -x "$ENV_DIR/bin/python" ]; then
  "$PY" -m venv "$ENV_DIR"
fi
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"
python --version

export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip}"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR"

python -m pip install --upgrade pip setuptools wheel

# Prefer uv when available; pip inside the fresh venv always works as a fallback.
if command -v uv >/dev/null 2>&1; then
  INSTALL=(uv pip install --python "$ENV_DIR/bin/python")
else
  INSTALL=(python -m pip install)
fi

case "$PYVER" in
  3.10|3.11)
    echo "Installing Python $PYVER compatibility pins + torch 2.6.0+cu124"
    "${INSTALL[@]}" -r gpu/requirements-py310.txt
    "${INSTALL[@]}" "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
    ;;
  *)
    echo "Installing Python >=3.12 pins + current PyTorch from the cu128 index"
    "${INSTALL[@]}" -r gpu/requirements-gpu.txt
    "${INSTALL[@]}" torch --index-url https://download.pytorch.org/whl/cu128
    ;;
esac

# Triton normally ships with the Linux CUDA PyTorch wheel; verify and advise if not.
if ! python -c "import triton" >/dev/null 2>&1; then
  echo "Triton is not installed. Installing a compatible Triton package..."
  "${INSTALL[@]}" triton
fi

echo
echo "=== Environment ready ==="
python -c "import torch, triton, faiss; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print('triton', triton.__version__); print('faiss', faiss.__version__)"
echo
echo "Activate it with:"
echo "  source $ENV_DIR/bin/activate"
echo "Then select a free GPU and run:"
echo "  export CUDA_VISIBLE_DEVICES=<free-gpu-index>"
echo "  bash gpu/run_all_gpu.sh"
