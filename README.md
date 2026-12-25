# CerealBench: A Small-Data Clustering Benchmark on 80 Cereals

A reproducible benchmark on 77 breakfast cereals and nine Min-Max-scaled nutritional features. It compares k-means, k-means++, e-means, o-means, and Ward linkage at k = 6, with 100 shared initializations, 100 subsamples, sensitivity analyses, and a five-seed check of the official GPU implementations.

[Project website](https://ahmecse.github.io/CerealBench/) · [GitHub repository](https://github.com/ahmecse/CerealBench) · [Paper PDF](CerealBench.pdf) · [Overleaf source](CerealBench_Overleaf.zip) · [GPU package](CerealBench_GPU.zip) · [BibTeX](CerealBench.bib)

## Status

- CPU benchmark: complete. 100 seeds per method, 100 subsamples, 24 tests pass.
- GPU reference check: complete. Official o-means CUDA/Triton and FAISS GPU e-means were run on seeds 0 to 4 on an NVIDIA GeForce RTX 4060 Ti (8 GB) under WSL2.
- Paper: 14 pages, ICML 2026 preprint style, with the GPU results in Appendix F.
- Next optional work: a large-k GPU stress test. The paper's k = 6 setting uses nlist = nprobe = 6, so the o-means search is exact and does not test its large-k speed claim.

## Main CPU results

100 shared initializations; SSE recomputed from final labels. o-means (CPU port) is the audited NumPy port.

| Method | SSE mean (SD) | Silhouette mean (SD) | Seed stability (ARI) | CPU median (ms) |
|---|---:|---:|---:|---:|
| k-means (random) | 14.579 (1.297) | 0.249 (0.048) | 0.588 | 1.56 |
| k-means++ | 13.819 (0.979) | 0.278 (0.033) | 0.648 | 2.64 |
| e-means | 13.508 (0.647) | 0.286 (0.028) | 0.710 | 53.63 |
| o-means (CPU port) | 13.773 (1.124) | 0.267 (0.052) | 0.657 | 13.35 |
| Ward | 12.705 | 0.313 | deterministic | 0.79 |

Ward has the lowest mean SSE and highest mean silhouette. Among stochastic methods, e-means has the lowest mean SSE and highest seed stability; its SSE and silhouette differences from o-means and k-means++ are not significant after Holm correction. o-means beats Ward's SSE in 26/100 CPU runs but has the heaviest bad tail. Only Ward avoids singleton clusters.

## GPU reference check

Five shared seeds (0 to 4); same 77 x 9 matrix and shared initial rows. Environment: NVIDIA GeForce RTX 4060 Ti (8 GB, compute capability 8.9), WSL2, Python 3.12.3, PyTorch 2.11.0+cu128, CUDA 12.8, Triton 3.6.0, faiss-cpu 1.16.1. All ten GPU runs returned six non-empty clusters.

| Run | Mean SSE (SD) | Mean silhouette (SD) | SSE range | Ward-beating seeds |
|---|---:|---:|---|---:|
| GPU o-means | 14.095 (0.609) | 0.263 (0.041) | 13.399 to 15.021 | 0/5 |
| CPU port o-means, same seeds | 13.835 (1.556) | 0.269 (0.068) | 12.486 to 16.355 | 0/5 |
| GPU e-means | 13.101 (0.506) | 0.297 (0.016) | 12.457 to 13.809 | 1/5 |
| CPU port e-means, same seeds | 13.201 (0.819) | 0.277 (0.050) | 12.457 to 14.217 | 1/5 |
| Ward | 12.705 | 0.313 | 12.705 | 0/5 |

These five-seed results are descriptive and do not replace the 100-seed CPU benchmark. The GPU run restored the pinned `_SPLIT_EPSILON = 1e-4` value before importing o-means, because FAISS 1.16.1 no longer exports it. The current wrapper applies this compatibility shim automatically. Raw rows, logs, environment, and the per-seed comparison are in `CerealBench/results/` and `CerealBench/notes/gpu_verification.md`.

## Hierarchical analysis

The Ward dendrogram uses the same 77 x 9 matrix and a data-derived cut at h = 1.886, the midpoint between the merges that reduce clusters from seven to six and from six to five. It gives six clusters of sizes 22, 19, 17, 11, 5, 3, SSE 12.705, and silhouette 0.313. Assignments match scikit-learn's Ward partition exactly (ARI = 1.000). Average, complete, and single linkage are compared in `CerealBench/figures/fig_linkage_dendrograms.png` and in the paper's main text. Ward is the only linkage without singleton clusters.

![Ward dendrogram of 77 breakfast cereals](CerealBench/figures/fig_ward_dendrogram.png)

## Paper, website, and source

- Project website: https://ahmecse.github.io/CerealBench/
- Paper PDF: `CerealBench.pdf` (14 pages: 8-page main body, Broader Impact, references, appendices). The title page lists the author, affiliation, code repository, and project page. Appendix F reports the GPU check.
- Overleaf source: `CerealBench_Overleaf.zip`. Upload to Overleaf, select `main.tex`, and compile with pdfLaTeX. The archive contains `icml2026.sty`, `icml2026.bst`, `forloop.sty`, `references.bib`, `CerealBench.bib`, the three figures, and the six tables used by the paper.
- Source in repository: `CerealBench/paper/`.
- BibTeX: `CerealBench.bib` (paper entry and cited works) or `CITATION.cff`.

## Repository map

```
CerealBench/
├── README.md
├── CerealBench.pdf
├── CerealBench_Overleaf.zip
├── CerealBench_GPU.zip
├── CerealBench.bib
├── CerealBench/
│   ├── README.md
│   ├── paper/                  # ICML source, styles, 14-page PDF, six used tables
│   ├── src/cerealbench/        # data, metrics, methods, o-means CPU port
│   ├── scripts/                # experiments, GPU wrappers, plots, audits
│   ├── gpu/                    # official o-means GPU code, setup, server guide
│   ├── results/                # CPU results, GPU rows, logs, summaries
│   ├── figures/                # publication figures
│   ├── tests/                  # 24 tests
│   └── requirements.txt, vendor/
├── docs/                       # GitHub Pages site and downloadable assets
├── verify_repo.py
├── requirements.txt
├── CITATION.cff
└── .gitignore
```

The public repository excludes the legacy course archive. The earlier long-named repository remains private with that archive.

## Reproduce CPU results

```powershell
uv venv .venv --python 3.14
uv pip install --python .venv/Scripts/python.exe -r CerealBench/requirements.txt

$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m unittest discover -s CerealBench/tests -p 'test_*.py' -v
.venv/Scripts/python.exe CerealBench/scripts/run_all.py
.venv/Scripts/python.exe CerealBench/scripts/verify_artifacts.py
.venv/Scripts/python.exe verify_repo.py
```

On Linux or macOS use `.venv/bin/python`.

## Reproduce the GPU check

`CerealBench_GPU.zip` contains the data, code, official o-means reference, both wrappers, environment setup, completed results, and logs. The guide `CerealBench/gpu/RUN_GPU_SERVER.md` gives the server commands and the Python 3.10 fallback path. On a compatible Linux GPU host:

```bash
cd CerealBench
bash gpu/setup_gpu_env.sh
source ~/.venvs/cerealbench-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=0
bash gpu/run_all_gpu.sh
```

The completed reference run used Python 3.12.3 and torch 2.11.0+cu128. The Python 3.10 and 3.11 setup path uses `requirements-py310.txt` with torch 2.6.0+cu124. The runner restores `_SPLIT_EPSILON` for FAISS 1.16.1 before importing o-means.

## Data and license

Data: 80 Cereals by Chris Crawford, 77 rows and 16 columns, CC BY-SA 3.0. The benchmark CSV is `CerealBench/data/cereal.csv` with SHA-256 `2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f`. The vendored o-means files retain the upstream MIT license. ICML 2026 style files retain their original terms. This is a preprint; ICML acceptance is not claimed.

## Citation

Use `CerealBench.bib` or `CITATION.cff`. Also cite Bessa et al. (2026), e-means; Bajaj, Nupur and Garg (2026), o-means; Crawford (2018), 80 Cereals; and the k-means, k-means++, Ward, and scikit-learn references in `CerealBench/paper/references.bib`.
