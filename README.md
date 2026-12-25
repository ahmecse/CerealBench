# CerealBench: Better Breakfasts, Better Baselines

**A reproducible small-data clustering benchmark on 77 breakfast cereals — comparing $k$-means, $k$-means++, e-means, o-means, and Ward linkage, with an ICML 2026 preprint, a readable hierarchical analysis, an Overleaf source package, and a separate NVIDIA GPU verification bundle.**

[**Project website**](https://ahmecse.github.io/CerealBench/) · [Paper PDF](CerealBench.pdf) · [Overleaf source](CerealBench_Overleaf.zip) · [BibTeX](CerealBench.bib) · [GPU bundle](CerealBench_GPU.zip) · [GitHub](https://github.com/ahmecse/CerealBench) · [GPU guide](CerealBench/gpu/README.md)

![Ward dendrogram of 77 breakfast cereals](CerealBench/figures/fig_ward_dendrogram.png)

## Next TODO

- [ ] **GPU verification is pending** — run the unmodified official o-means CUDA/Triton trainer and the FAISS e-means GPU path on a compatible NVIDIA GPU (compute capability ≥ 8.0), using the same 77×9 data and shared initial centres as the CPU benchmark.
- [ ] Record GPU SSE, silhouette, resolved recipes, timings, and the GPU/PyTorch/Triton versions under `CerealBench/results/gpu_omeans/` and `CerealBench/results/gpu_emeans/`.
- [ ] Compare the official GPU outputs with the audited CPU port, then update the paper appendix, README, and project website.

**Status: the CPU benchmark, paper, and hierarchical analysis are complete. The GPU code and runnable package are ready, but the GPU run has not been completed yet; GPU results will be updated soon.** No GPU numbers are claimed in this revision.

## Overview

CerealBench compares five pre-specified clustering configurations on the same 77×9 Min–Max-scaled nutritional matrix at $k=6$:

1. $k$-means with random initialization (scikit-learn, Lloyd)
2. $k$-means++ (scikit-learn, Lloyd)
3. e-means with random initialization (FAISS 1.16.1 `NumpyEmeans`, default auto schedule)
4. o-means with its default configuration (audited NumPy CPU port of the reference at commit `9ecbf0c`)
5. agglomerative clustering with Ward linkage, plus average/complete/single linkage sensitivity

The study uses **100 shared initializations**, **100 data subsamples**, four linkage criteria, missing-value sensitivity, batch-law and epoch-budget ablations, $k$-sensitivity, and single-threaded CPU timings. SSE is always recomputed from final hard labels; ARI/NMI measure agreement, not accuracy. The paper’s primary results are CPU-only; the official GPU reference checks are packaged separately and stay explicitly pending until run.

![CerealBench workflow: data → preprocessing → five configurations → evaluation/stress tests → artifact release, with a separate pending GPU branch](docs/assets/fig_pipeline.svg)

*Source-backed workflow from the repository. The GPU branch is deliberately separate and pending; no GPU numbers are claimed.*

## Headline results

| Method | SSE mean (SD) | Silhouette mean (SD) | Seed stability (ARI) | CPU median (ms) |
|---|---:|---:|---:|---:|
| $k$-means (random) | 14.579 (1.297) | 0.249 (0.048) | 0.588 | 1.56 |
| $k$-means++ | 13.819 (0.979) | 0.278 (0.033) | 0.648 | 2.64 |
| e-means | 13.508 (0.647) | 0.286 (0.028) | 0.710 | 53.63 |
| o-means$^\dagger$ (CPU port) | 13.773 (1.124) | 0.267 (0.052) | 0.657 | 13.35 |
| **Ward** | **12.705** | **0.313** | deterministic | **0.79** |

- **Ward** is the strongest single-run baseline: lowest mean SSE, highest mean silhouette, highest subsample stability (0.761), and fastest measured implementation.
- **e-means** is the best stochastic method by mean SSE/silhouette and initialization stability, but after Holm correction its SSE/silhouette advantages over o-means and $k$-means++ are not statistically reliable.
- **o-means$^\dagger$** beats Ward's SSE in 26/100 runs (highest per-run rate among stochastic methods) but has the heaviest bad tail.
- With 20 runs, $k$-means++, e-means, and o-means$^\dagger$ each reach the best observed SSE (12.457); Ward remains best for a single run.
- Linkage matters: only Ward avoids singleton clusters; complete linkage is second on SSE, single linkage is worst.
- Default schedules matter: e-means' quality law gives $B=1$ and 385 updates, while o-means' throughput law gives $B=8$ and 50 updates.

$^\dagger$ o-means results are from the audited CPU port; see [GPU reference](#gpu-reference-and-pending-status).

## Hierarchical analysis and dendrograms

The Ward and linkage figures are generated from the same 77×9 matrix with a cut derived from the linkage heights, not hard-coded:

- [Ward dendrogram PNG](CerealBench/figures/fig_ward_dendrogram.png) · [PDF](CerealBench/figures/fig_ward_dendrogram.pdf) · [high-resolution PNG](CerealBench/figures/ward_dendrogram_highres.png)
- [All four linkage dendrograms PNG](CerealBench/figures/fig_linkage_dendrograms.png) · [PDF](CerealBench/figures/fig_linkage_dendrograms.pdf)
- Script: [`CerealBench/scripts/make_hierarchical_plots.py`](CerealBench/scripts/make_hierarchical_plots.py)
- Outputs: `CerealBench/results/hierarchical_analysis.json`, `CerealBench/results/hierarchical_assignments.csv`

The cut is derived from the linkage matrix: `h = 1.886` is the midpoint between the heights of the merges that reduce the number of clusters from seven to six and from six to five. It yields exactly six clusters of sizes **22, 19, 17, 11, 5, 3**, SSE **12.705**, silhouette **0.313**. The dendrogram assignments match scikit-learn's independent Ward implementation exactly (ARI = 1.000) and match the paper's linkage table. Only Ward avoids singleton clusters.

![Linkage comparison: Ward, average, complete, single](CerealBench/figures/fig_linkage_dendrograms.png)

## Paper, website, and Overleaf

- **Project website:** <https://ahmecse.github.io/CerealBench/> — abstract, results, figures, pipeline diagram, artifacts, GPU status, and BibTeX.
- **ICML 2026 preprint-style paper:** [`CerealBench.pdf`](CerealBench.pdf) — 17 pages incl. references and appendices (8-page main body + Broader Impact + references + appendices with Ward/linkage dendrograms and the GPU status protocol). The ICML style is used in preprint mode; no acceptance is claimed.
- **Overleaf source:** [`CerealBench_Overleaf.zip`](CerealBench_Overleaf.zip) — self-contained `main.tex`, `icml2026.sty`, `icml2026.bst`, `forloop.sty`, `references.bib`, figures, and tables. Upload to Overleaf, set `main.tex` as the main document, compile with pdfLaTeX; the included `.bbl` gives a first-pass build.
- **Source in repo:** [`CerealBench/paper/`](CerealBench/paper/)
- **BibTeX:** [`CerealBench.bib`](CerealBench.bib) (paper entry + cited works) or [`CITATION.cff`](CITATION.cff).

## GPU reference and pending status

The primary benchmark is CPU-only: FAISS `NumpyEmeans` for e-means and an audited NumPy port for o-means. The port reproduces the reference schedule and training mathematics for the exact-assignment regime; at $k=6$ the reference schedule sets `nlist=nprobe=6`, so every cell and every centroid is scored. Details: [`CerealBench/notes/omeans_port.md`](CerealBench/notes/omeans_port.md) and Appendix B of the paper.

> **GPU status — pending:** The official o-means CUDA/Triton and FAISS e-means GPU runs have not been completed yet. The unmodified reference code, wrappers, preflight, and a ready-to-run bundle are included; GPU results, timings, and notes will be updated soon after a run on a compatible NVIDIA GPU. No GPU numbers are claimed.

**Ready-to-run GPU bundle:** [`CerealBench_GPU.zip`](CerealBench_GPU.zip) — minimal project with data, code, official reference, both wrappers, `setup_gpu_env.sh`, `run_all_gpu.sh`, and [`gpu/RUN_GPU_SERVER.md`](CerealBench/gpu/RUN_GPU_SERVER.md).

Key points for the run:

- Requires an NVIDIA GPU with compute capability **≥ 8.0**, CUDA-enabled PyTorch, Triton, and `faiss-cpu==1.16.1`. **Linux/WSL2 is strongly recommended.**
- `bash gpu/setup_gpu_env.sh` picks the first available of Python 3.12 / 3.11 / 3.10. On Python 3.10/3.11 it installs `requirements-py310.txt` + `torch==2.6.0+cu124`; on Python ≥3.12 it installs `requirements-gpu.txt` + current PyTorch (cu128 example).
- Select a free GPU (`export CUDA_VISIBLE_DEVICES=<index>`) and run `bash gpu/run_all_gpu.sh`. Results are packaged as `cerealbench_gpu_results_<timestamp>.tar.gz`.
- Outputs go to `CerealBench/results/gpu_omeans/` and `gpu_emeans/` (git-ignored); the shipped CPU results are not overwritten.
- At $k=6$ o-means’s search is exact; the GPU run is an implementation-consistency check, not a large-$k$ speed test.

## Install and run (CPU)

The maintained implementation is entirely Python (Python ≥3.10; tested on Python 3.14.8). From the repository root:

```powershell
uv venv .venv --python 3.14
uv pip install --python .venv/Scripts/python.exe -r CerealBench/requirements.txt

# Unit + validation tests (23 tests)
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m unittest discover -s CerealBench/tests -p 'test_*.py' -v

# Full pipeline: main benchmark, linkage, dendrograms, subsamples, sensitivity, runtime
.venv/Scripts/python.exe CerealBench/scripts/run_all.py

# Artifact audit: results, PDF layout, citations, fonts, hierarchical assets, GPU vendoring
.venv/Scripts/python.exe CerealBench/scripts/verify_artifacts.py

# Repository + website + archive audit
.venv/Scripts/python.exe verify_repo.py
```

On Linux/macOS use `.venv/bin/python`. All maintained scripts resolve paths relative to the repository or `CerealBench/`.

### Rebuild the PDF

```bash
cd CerealBench/paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The paper uses the official ICML 2026 style files in `CerealBench/paper/` (`icml2026.sty`, `icml2026.bst`, `forloop.sty`) in preprint mode. A full TeX installation is required; the Overleaf zip is the easiest path if you do not have one.

## Repository map

```
Recommendataion-System/
├── README.md                         # this page
├── CerealBench.pdf                   # paper PDF (ICML 2026 preprint style)
├── CerealBench_Overleaf.zip          # Overleaf-ready source archive
├── CerealBench_GPU.zip               # ready-to-run GPU verification bundle (pending results)
├── CerealBench.bib                   # BibTeX (paper + cited works)
├── CerealBench/                      # reproducible benchmark project
│   ├── README.md                     # detailed project guide
│   ├── paper/                        # ICML source, style files, PDF, tables/figures
│   ├── src/cerealbench/              # data, metrics, methods, CPU o-means port
│   ├── scripts/                      # experiments, GPU wrappers, plots, audits
│   ├── gpu/                          # unmodified official o-means GPU code + setup
│   ├── results/                      # raw/derived results and validation records
│   ├── figures/                      # publication figures incl. dendrograms
│   ├── tests/                        # 23 tests
│   ├── notes/                        # protocol, literature, o-means audit
│   └── requirements.txt, vendor/
├── docs/                             # GitHub Pages project site + downloadable assets
├── verify_repo.py                    # repository / website / PDF audit
├── requirements.txt                  # CPU environment
├── CITATION.cff
└── .gitignore
```

## Data and licenses

The data are the 77-row Kaggle **80 Cereals** dataset by Chris Crawford, licensed **CC BY-SA 3.0**. The canonical CSV used by the benchmark is `CerealBench/data/cereal.csv` (SHA-256 `2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f`).

The vendored o-means GPU files retain their upstream **MIT** license and headers (`CerealBench/gpu/o_means_ref/LICENSE`). FAISS, scikit-learn, and the ICML 2026 style files are used under their respective terms. The paper is a preprint; no ICML acceptance is claimed.

## Citation

Please cite the paper (BibTeX in [`CerealBench.bib`](CerealBench.bib); metadata in [`CITATION.cff`](CITATION.cff)) and the underlying methods/dataset:

- Muhe (2026), *CerealBench: A Small-Data Benchmark of e-means, o-means, k-means, and Ward Clustering*, preprint.
- Bessa et al. (2026), *e-means: outperforming k-means (in one-tenth the epochs)*, arXiv:2611.09501.
- Bajaj, Nupur & Garg (2026), *o-means: e-means with a two-level assignment*, Owlgebra AI / FAISS fork, commit `9ecbf0c`.
- Crawford (2018), *80 Cereals*, Kaggle.
