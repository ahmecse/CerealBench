# CerealBench package

Python package, experiment scripts, data, and the pinned official GPU reference for the CerealBench benchmark. See the [repository README](../README.md), the [project page](https://ahmecse.github.io/CerealBench/), and the [full LaTeX project](../CerealBench_ICML2027.zip).

## Contents

- `data/cereal.csv`: 80 Cereals dataset, 77 rows, 16 columns; SHA-256 pinned in the paper.
- `src/cerealbench/`: data loading, shared metrics (SSE, silhouette, ARI, NMI), method wrappers, and the audited o-means CPU port.
- `scripts/`: experiments (`run_all.py`), analysis and plotting (`analyze_results.py`, `make_figures.py`, `make_tables.py`), GPU wrappers (`run_gpu_omeans.py`, `run_gpu_emeans.py`, `gpu_check.py`), and audits.
- `gpu/`: the unmodified official o-means reference at commit 9ecbf0c, environment setup, run guide, and requirements for Python 3.12+ and the Python 3.10/3.11 fallback.
- `tests/`: unit tests and GPU reference checks.

## CPU benchmark

```powershell
uv venv .venv --python 3.14
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
$env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
.venv/Scripts/python.exe -m unittest discover -s tests -p "test_*.py" -v
.venv/Scripts/python.exe scripts/run_all.py
```

## GPU reference check

```bash
bash gpu/setup_gpu_env.sh
source ~/.venvs/cerealbench-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=0
bash gpu/run_all_gpu.sh
```

The completed run used Python 3.12.3 and torch 2.11.0+cu128 on an NVIDIA GeForce RTX 4060 Ti (8 GB) under WSL2. `run_gpu_omeans.py` restores the pinned `_SPLIT_EPSILON = 1e-4` value for FAISS 1.16.1 before importing the reference; the vendored files are unchanged.
