# CerealBench

A comparison of k-means, e-means, o-means, and hierarchical clustering on a small-data benchmark.

[Project page](https://ahmecse.github.io/CerealBench/) · [GitHub](https://github.com/ahmecse/CerealBench) · [Paper PDF](docs/assets/CerealBench.pdf) · [Full LaTeX ZIP](CerealBench_ICML2027.zip) · [GPU package](docs/assets/CerealBench_GPU.zip) · [BibTeX](CerealBench.bib)

CerealBench compares random-start k-means, k-means++, e-means, o-means, and hierarchical clustering (Ward, average, complete, and single linkage) on 77 breakfast cereals with nine Min-Max-scaled nutritional features at k = 6, over 100 shared initializations, with SSE recomputed from final labels. A five-seed run of the official GPU implementations on an NVIDIA GeForce RTX 4060 Ti is reported in the paper.

## Main results

100 shared initializations; o-means (CPU port) is the audited NumPy port of the official CUDA/Triton trainer.

| Method | SSE mean (SD) | Silhouette mean | Seed stability (ARI) | CPU median (ms) |
|---|---:|---:|---:|---:|
| k-means (random) | 14.579 (1.297) | 0.249 | 0.588 | 1.56 |
| k-means++ | 13.819 (0.979) | 0.278 | 0.648 | 2.64 |
| e-means | 13.508 (0.647) | 0.286 | 0.710 | 53.63 |
| o-means (CPU port) | 13.773 (1.124) | 0.267 | 0.657 | 13.35 |
| Ward | 12.705 | 0.313 | deterministic | 0.79 |

Ward has the lowest mean SSE and the highest mean silhouette; every stochastic method is reliably worse (Holm-adjusted p < 0.0001). e-means has the best stochastic mean SSE and seed stability, but its differences from o-means and k-means++ are not reliable after Holm correction. o-means beats Ward's SSE in 26/100 runs and has the heaviest bad tail. At k = 6 the o-means search is exact (nlist = nprobe = 6), so this benchmark tests out-of-regime defaults, not the large-k speed claim.

## GPU reference check

Five seeds (0 to 4), same 77 x 9 matrix and shared starts. Host: NVIDIA GeForce RTX 4060 Ti (8 GB), WSL2, Python 3.12.3, PyTorch 2.11.0+cu128, CUDA 12.8, Triton 3.6.0, faiss-cpu 1.16.1.

| Run | Mean SSE (SD) | Mean silhouette | Ward-beating seeds |
|---|---:|---:|---:|
| GPU o-means | 14.095 (0.609) | 0.263 | 0/5 |
| CPU port o-means, same seeds | 13.835 (1.556) | 0.269 | 0/5 |
| GPU e-means | 13.101 (0.506) | 0.297 | 1/5 |
| CPU port e-means, same seeds | 13.201 (0.819) | 0.277 | 1/5 |

All ten GPU runs returned six non-empty clusters. Five seeds are descriptive, not an inferential test. FAISS 1.16.1 no longer exports `_SPLIT_EPSILON`, which the pinned o-means reference imports; the wrapper restores the pinned value 1e-4 before import, and the vendored reference files are unchanged.

## Paper

- `CerealBench_ICML2027.zip`: full LaTeX project with the official ICML 2027 style (main.tex, icml2027.sty, icml2027.bst, bibliography, four figures, six tables, compiled PDF).
- PDF: `docs/assets/CerealBench.pdf`. 15 pages, no appendix: all 11 tables and four figures are in the numbered main body, followed by the Impact Statement, AI Disclosure Statement, and references.
- Title page: Ahmed Shmels Muhe, School of Software Technology, Dalian University of Technology, with the code repository and project page.
- Title: CerealBench: An Empirical Comparison of k-means, e-means, o-means, and Hierarchical Clustering in Small Benchmark Data.

## Repository

```
CerealBench/
├── README.md
├── CerealBench_ICML2027.zip   # full LaTeX project
├── CerealBench.bib
├── CITATION.cff
├── CerealBench/
│   ├── data/cereal.csv        # 77 rows, 16 columns, SHA-256 pinned
│   ├── src/cerealbench/       # data, metrics, methods, o-means CPU port
│   ├── scripts/               # experiments, GPU wrappers, plots, audits
│   ├── gpu/                   # official o-means reference, setup, run guide
│   ├── tests/                 # unit and GPU reference checks
│   └── requirements.txt
└── docs/                      # GitHub Pages site and downloadable assets
```

Run the tests:

```powershell
uv venv .venv --python 3.14
uv pip install --python .venv/Scripts/python.exe -r CerealBench/requirements.txt
.venv/Scripts/python.exe -m unittest discover -s CerealBench/tests -p "test_*.py" -v
```

The experiments that produced the paper numbers are in `CerealBench/scripts/` (`run_all.py` runs the benchmark and `analyze_results.py`, `make_figures.py`, and `make_tables.py` build the outputs). The GPU run is reproduced with `CerealBench/gpu/setup_gpu_env.sh` and `CerealBench/gpu/run_all_gpu.sh`; see `CerealBench/gpu/README.md` and `CerealBench/gpu/RUN_GPU_SERVER.md`.

## Data and license

Data: 80 Cereals by Chris Crawford, CC BY-SA 3.0, via the public mirror documented in the paper. Vendored o-means files retain the upstream MIT license. ICML 2027 style files are from media.icml.cc. This is a preprint; ICML acceptance is not claimed.
