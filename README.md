# CerealBench

[![CI](https://github.com/ahmecse/CerealBench/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmecse/CerealBench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

A small-data benchmark comparing k-means, k-means++, e-means, o-means, and hierarchical clustering (Ward, average, complete, and single linkage).

[Project page](https://ahmecse.github.io/CerealBench/) | [Paper PDF](docs/assets/CerealBench.pdf) | [LaTeX source](artifacts/CerealBench_ICML2027.zip) | [GPU reference package](docs/assets/CerealBench_GPU.zip) | [BibTeX](artifacts/CerealBench.bib)

## Overview

CerealBench evaluates five single-run configurations and four hierarchical linkages on 77 breakfast cereals with nine Min-Max-scaled nutritional features at k = 6. Every method receives the same matrix, metrics, and test protocol; stochastic methods run on 100 shared seeds, and stability is measured over 100 data subsamples. A five-seed CPU-versus-GPU check of the official o-means CUDA/Triton trainer and FAISS GPU e-means is also included.

### Main results

100 shared initializations; o-means (CPU port) is the audited NumPy port of the official CUDA/Triton trainer.

| Method | SSE mean (SD) | Silhouette mean | Seed stability (ARI) | CPU median (ms) |
|---|---:|---:|---:|---:|
| k-means (random) | 14.579 (1.297) | 0.249 | 0.588 | 1.56 |
| k-means++ | 13.819 (0.979) | 0.278 | 0.648 | 2.64 |
| e-means | 13.508 (0.647) | 0.286 | 0.710 | 53.63 |
| o-means (CPU port) | 13.773 (1.124) | 0.267 | 0.657 | 13.35 |
| Ward | 12.705 | 0.313 | deterministic | 0.79 |

Ward has the lowest mean SSE and the highest mean silhouette; every stochastic method is reliably worse (Holm-adjusted p < 0.0001). Among randomized methods e-means has the best mean SSE and seed stability, but only random k-means is reliably worse after Holm correction. o-means beats Ward's SSE in 26/100 runs and has the heaviest bad tail. At k = 6 the o-means search is exact (nlist = nprobe = 6), so this benchmark tests out-of-regime defaults, not the large-k speed claim.

### GPU reference check

Seeds 0 to 4; NVIDIA GeForce RTX 4060 Ti (8 GB), WSL2, Python 3.12.3, PyTorch 2.11.0+cu128, CUDA 12.8, Triton 3.6.0, faiss-cpu 1.16.1.

| Run | Mean SSE (SD) | Mean silhouette | Ward-beating seeds |
|---|---:|---:|---:|
| GPU o-means | 14.095 (0.609) | 0.263 | 0/5 |
| CPU port o-means, same seeds | 13.835 (1.556) | 0.269 | 0/5 |
| GPU e-means | 13.101 (0.506) | 0.297 | 1/5 |
| CPU port e-means, same seeds | 13.201 (0.819) | 0.277 | 1/5 |

All ten GPU runs returned six non-empty clusters. Five seeds are descriptive, not an inferential test. FAISS 1.16.1 does not export `_SPLIT_EPSILON`, which the pinned o-means reference imports; the wrapper restores the pinned value 1e-4 in-process and the vendored reference files are unchanged.

## Paper

- Title: **CerealBench: An Empirical Comparison of k-means, e-means, o-means, and Hierarchical Clustering in Small Benchmark Data**
- 15 pages, no appendix. All 11 tables and four figures are in the numbered main body, followed by the Impact Statement, AI Disclosure Statement, and references.
- Official ICML 2027 style (`icml2027.sty`, `icml2027.bst`). Preprint format.
- Title page: Ahmed Shmels Muhe, School of Software Technology, Dalian University of Technology, Dalian, China, with code and project links.
- Download: [PDF](docs/assets/CerealBench.pdf) and [full LaTeX project](artifacts/CerealBench_ICML2027.zip).

## Project structure

```text
CerealBench/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   ├── pull_request_template.md
│   └── workflows/ci.yml          # install, unit tests, repository and artifact audits
├── .editorconfig
├── .gitignore
├── CHANGELOG.md
├── CITATION.cff
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE                       # MIT for code; data license noted separately
├── Makefile                      # install, test, verify, reproduce, clean
├── README.md
├── SECURITY.md
├── pyproject.toml                # installable cerealbench package (src layout)
├── requirements.txt              # pinned benchmark environment
├── artifacts/
│   ├── README.md
│   ├── CerealBench_ICML2027.zip  # full ICML 2027 LaTeX project
│   ├── CerealBench.pdf           # compiled 15-page paper
│   └── CerealBench.bib
├── data/
│   ├── README.md                 # source, license, SHA-256, preprocessing notes
│   └── cereal.csv                # 77 rows x 16 columns
├── docs/                         # GitHub Pages project site
│   ├── .nojekyll
│   ├── README.md
│   ├── index.html
│   ├── script.js
│   ├── styles.css
│   └── assets/                   # PDF, LaTeX ZIP, GPU ZIP, BibTeX, figures
├── gpu/
│   ├── README.md
│   ├── REFERENCE.md
│   ├── RUN_GPU_SERVER.md
│   ├── requirements-gpu.txt
│   ├── requirements-py310.txt
│   ├── run_all_gpu.sh
│   ├── setup_gpu_env.sh
│   └── o_means_ref/              # unmodified official o-means trainer, hashes pinned
├── scripts/
│   ├── _common.py
│   ├── _gpu_common.py
│   ├── run_all.py                # CPU benchmark entry point
│   ├── run_*.py                  # main, linkage, subsample, runtime, missing, schedule, epoch, k
│   ├── analyze_results.py
│   ├── make_figures.py
│   ├── make_hierarchical_plots.py
│   ├── make_tables.py
│   ├── gpu_check.py
│   ├── run_gpu_omeans.py         # official o-means GPU wrapper + FAISS shim
│   ├── run_gpu_emeans.py
│   ├── validate_omeans.py
│   ├── verify_artifacts.py
│   └── verify_repo.py
├── src/
│   └── cerealbench/
│       ├── __init__.py
│       ├── data.py
│       ├── metrics.py
│       ├── methods.py
│       └── omeans_cpu.py         # audited CPU port of o-means
└── tests/
    ├── test_data_metrics.py
    ├── test_methods.py
    ├── test_omeans_cpu.py
    └── test_hierarchy_gpu.py
```

Generated outputs (`results/`, `figures/`, `build/`, virtual environments) are ignored by Git. The paper and its LaTeX source are versioned under `artifacts/`, and website copies live under `docs/assets/`.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m unittest discover -s tests -p "test_*.py" -v
python scripts/verify_repo.py
python scripts/verify_artifacts.py
```

Or use `make test` and `make verify`. Python 3.10 or newer is required; the paper's environment is Python 3.14.8.

As an installable package:

```bash
python -m pip install -e .
python -c "import cerealbench; print(cerealbench.__version__)"
```

## Reproducing the results

The experiment scripts are in `scripts/`. `python scripts/run_all.py` runs the CPU benchmark; `analyze_results.py`, `make_figures.py`, `make_hierarchical_plots.py`, and `make_tables.py` build summaries, figures, and tables from the saved CSVs. Each experiment writes a manifest with the seed range, data policy, pinned versions, and thread settings.

The GPU reference check is run on a compatible NVIDIA host:

```bash
bash gpu/setup_gpu_env.sh
source ~/.venvs/cerealbench-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=0
bash gpu/run_all_gpu.sh
```

See `gpu/README.md`, `gpu/RUN_GPU_SERVER.md`, and `gpu/REFERENCE.md` for details and the Python 3.10/3.11 fallback.

## Data and license

- Data: 80 Cereals by Chris Crawford, CC BY-SA 3.0, via the public mirror documented in the paper. SHA-256: `2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f`. See `data/README.md`.
- Code: MIT License (see `LICENSE`).
- Vendored `gpu/o_means_ref` retains its upstream MIT license. ICML 2027 style files in the artifacts retain the terms of their source.
- This is a preprint; ICML acceptance is not claimed.

## Citation

Use `artifacts/CerealBench.bib` or `CITATION.cff`.

## Contributing and security

See `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, and `SECURITY.md`. Issues and pull requests are welcome; changes to reported numbers must include the saved output that produces them.
