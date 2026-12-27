# CerealBench: An Empirical Comparison of k-means, e-means, o-means, and Hierarchical Clustering on Small Tabular Data

**CerealBench: k-means vs. e-means, o-means, and Hierarchical Clustering**

[![CI](https://github.com/ahmecse/CerealBench/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmecse/CerealBench/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

CerealBench is a reproducible empirical comparison of clustering algorithms on small tabular data. It evaluates random-start **k-means**, **k-means++**, **e-means**, **o-means**, and **hierarchical clustering** (Ward, average, complete, and single linkage) on 77 breakfast cereals across nine Min-Max-scaled nutritional features (`k = 6`).

Every method receives the same preprocessed matrix, shared evaluation metrics (SSE recomputed from final hard labels, silhouette score, ARI, NMI, and runtime), and statistical test protocol. Randomized methods run across 100 shared seeds, stability is measured over 100 data subsamples, and a five-seed GPU check verifies the official CUDA/Triton implementations against the audited CPU port.

[Project Page](https://ahmecse.github.io/CerealBench/) | [Statistical Analysis Project Report](docs/assets/CerealBench_DUT_Report_v9.pdf) | [GPU Reference Package](docs/assets/CerealBench_GPU.zip) | [Dataset (`cereal.csv`)](data/cereal.csv)

## Statistical Analysis Project

The final Multivariate Statistical Analysis course project report is available as a [17-page PDF](docs/assets/CerealBench_DUT_Report_v9.pdf) and as a [source ZIP](docs/assets/CerealBench_DUT_Report_v9.zip). It includes the DUT cover, the Chinese basic-information page, and the English report body. The code, data, and saved results in this repository remain the reproduction source.

## Key Results (`k = 6`, 100 Shared Seeds)

| Method | Mean SSE (SD) | Silhouette | Seed ARI | Subsample ARI | Beats Ward | CPU Runtime (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ward** | **12.705** (0.000) | **0.313** | — | **0.761** | — | **0.79** |
| **e-means** | 13.508 (0.647) | 0.286 | **0.710** | 0.666 | 11/100 | 53.63 |
| **o-means** (CPU port) | 13.773 (1.124) | 0.267 | 0.657 | 0.636 | **26/100** | 13.35 |
| **k-means++** | 13.819 (0.979) | 0.278 | 0.648 | 0.644 | 20/100 | 2.64 |
| **k-means (random)** | 14.579 (1.297) | 0.249 | 0.588 | 0.583 | 5/100 | 1.56 |

- **Ward linkage** leads every single-run metric and outperforms all randomized methods (Holm-adjusted `p < 0.0001`) as well as complete (SSE 16.536), average (18.115), and single linkage (22.698).
- **Schedule ablation (`2 × 2`)**: At `k = 6`, o-means checks every centroid directly (`nlist = nprobe = 6`); e-means and o-means perform similarly under the quality law (Holm `p = 0.531`), while e-means outperforms o-means under the throughput law (13.218 vs. 13.773, Holm `p < 0.0001`).
- **GPU check (5 seeds, RTX 4060 Ti)**: o-means scores 14.095 on GPU vs. 13.835 on CPU (silhouette 0.263 vs. 0.269); e-means scores 13.101 on GPU vs. 13.201 on CPU (silhouette 0.297 vs. 0.277), with all runs returning six non-empty clusters.

## What Is Implemented

- `src/cerealbench/data.py`: loads the 80 Cereals table, handles `-1` missing-value sentinels (median imputation by default), and applies Min-Max scaling.
- `src/cerealbench/metrics.py`: within-cluster SSE recomputed from final hard labels, Euclidean silhouette score, ARI, NMI, and cluster-size utilities.
- `src/cerealbench/methods.py`: random-start k-means, k-means++, e-means, and hierarchical clustering (Ward, average, complete, single).
- `src/cerealbench/omeans_cpu.py`: audited NumPy port of the o-means training loop for the exact-assignment regime at small `k`.
- `scripts/run_*.py`: experiment runners for main runs, linkage sensitivity, subsampling, runtime, schedule ablation, missing-value handling, epoch budget, and `k` sensitivity.
- `scripts/analyze_results.py`, `scripts/make_figures.py`, `scripts/make_hierarchical_plots.py`, `scripts/make_tables.py`: statistical summaries, publication figures, and LaTeX tables rebuilt directly from saved CSVs.
- `gpu/`: official o-means CUDA/Triton reference (hash-pinned), FAISS GPU e-means runner, environment setup scripts, and validation protocol.

## Project Structure

```text
CerealBench/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   ├── pull_request_template.md
│   └── workflows/ci.yml          # install, tests, repository and setup audits
├── .editorconfig
├── .gitignore
├── CHANGELOG.md
├── CITATION.cff
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── Makefile                      # install, test, verify, reproduce, clean
├── README.md
├── SECURITY.md
├── pyproject.toml                # installable cerealbench package (src layout)
├── requirements.txt              # pinned benchmark environment
├── data/
│   ├── README.md                 # source, license, SHA-256, preprocessing notes
│   └── cereal.csv                # 77 rows x 16 columns
├── docs/                         # GitHub Pages project page
│   ├── .nojekyll
│   ├── README.md
│   ├── abstract.html
│   ├── index.html
│   ├── styles.css
│   └── assets/                   # GPU reference, abstract PDF, citation file, project report PDF/ZIP, four figures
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
│   ├── run_*.py
│   ├── analyze_results.py
│   ├── make_figures.py
│   ├── make_hierarchical_plots.py
│   ├── make_tables.py
│   ├── gpu_check.py
│   ├── run_gpu_omeans.py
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
│       └── omeans_cpu.py
└── tests/
    ├── test_data_metrics.py
    ├── test_methods.py
    ├── test_omeans_cpu.py
    └── test_hierarchy_gpu.py
```

## Quick Start

Python 3.10 or newer is required (the pinned environment was tested on Python 3.14.8).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m unittest discover -s tests -p "test_*.py" -v
python scripts/verify_repo.py
python scripts/verify_artifacts.py
```

Alternatively, run `make test` and `make verify`.

To install as an editable package:

```bash
python -m pip install -e .
python -c "import cerealbench; print(cerealbench.__version__)"
```

## Reproducing the Experiments

Run the full CPU suite:

```bash
python scripts/run_all.py
```

Rebuild all statistical summaries, figures, and tables from the saved CSVs:

```bash
python scripts/analyze_results.py
python scripts/make_figures.py
python scripts/make_hierarchical_plots.py
python scripts/make_tables.py
```

Individual experiments can be executed directly from `scripts/`:

| Script | Experiment |
| :--- | :--- |
| `run_main.py` | 100 shared seeds for k-means, k-means++, e-means, o-means CPU port, and Ward |
| `run_linkage.py` | Ward, average, complete, and single linkage comparison |
| `run_subsample.py` | 100 random subsamples for stability and full-data agreement |
| `run_runtime.py` | 120 warm single-threaded CPU fit times per method |
| `run_schedule_ablation.py` | `2 × 2` batch-law ablation (quality vs. throughput) |
| `run_missing_sensitivity.py` | Median imputation, mean imputation, and complete-case sensitivity |
| `run_epoch_budget.py` | Epoch-budget sensitivity |
| `run_k_sensitivity.py` | Exploratory `k` sensitivity |
| `run_gpu_omeans.py`, `run_gpu_emeans.py` | Official five-seed GPU reference runs |

Each experiment records its seed range, data policy, pinned package versions, and thread settings alongside per-run labels, summary CSVs, and fitted configurations. Every SSE value can be independently recomputed from the saved labels using `src/cerealbench/metrics.py`.

## GPU Reference Check

The optional GPU verification runs on a compatible NVIDIA host and does not alter the CPU results:

```bash
bash gpu/setup_gpu_env.sh
source ~/.venvs/cerealbench-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=0
bash gpu/run_all_gpu.sh
```

See [`gpu/README.md`](gpu/README.md), [`gpu/RUN_GPU_SERVER.md`](gpu/RUN_GPU_SERVER.md), and [`gpu/REFERENCE.md`](gpu/REFERENCE.md) for setup details, the Python 3.10/3.11 fallback.

## Data
- **Dataset:** *80 Cereals* by Chris Crawford ([Kaggle](https://www.kaggle.com/datasets/crawford/80-cereals)), licensed under CC BY-SA 3.0, mirrored at [github.com/amalieshi/2022Q3_breakfast_cereal](https://github.com/amalieshi/2022Q3_breakfast_cereal) (see [`data/README.md`](data/README.md) for SHA-256 checksums and preprocessing notes).

## References

1. **o-means:** Rahul Bajaj, Jaya Nupur, and Anuj Garg. *o-means: e-means with a Two-Level Assignment*. GitHub repository, Owlgebra AI fork of FAISS, 2026 (reference commit `9ecbf0c`). [github.com/owlgebra-ai/faiss/tree/main/contrib/o_means](https://github.com/owlgebra-ai/faiss/tree/main/contrib/o_means)
2. **k-means:** Stuart P. Lloyd. *Least Squares Quantization in PCM*. IEEE Transactions on Information Theory, 28(2):129–137, 1982. [doi:10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)
3. **k-means++:** David Arthur and Sergei Vassilvitskii. *k-means++: The Advantages of Careful Seeding*. In *Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, pp. 1027–1035, 2007.
4. **e-means:** Swann Bessa, Pierre-Emmanuel Mazaré, Gergely Szilvasy, Loic Cabannes, Hugo Touvron, David Picard, Matthijs Douze, and Hervé Jégou. *e-means: Outperforming k-means (in One-Tenth the Epochs)*. arXiv preprint, 2026. [arXiv:2611.09501](https://arxiv.org/abs/2611.09501)
5. **Ward linkage:** Joe H. Ward, Jr. *Hierarchical Grouping to Optimize an Objective Function*. Journal of the American Statistical Association, 58(301):236–244, 1963. [doi:10.1080/01621459.1963.10500845](https://doi.org/10.1080/01621459.1963.10500845)
