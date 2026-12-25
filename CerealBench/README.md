# CerealBench

**A small-data benchmark of e-means, o-means, $k$-means, and Ward clustering on the 80 Cereals dataset.**

[Project website](https://ahmecse.github.io/CerealBench/) · [Paper](https://ahmecse.github.io/CerealBench/assets/CerealBench.pdf) · [Overleaf source](https://ahmecse.github.io/CerealBench/assets/CerealBench_Overleaf.zip) · [GPU bundle](https://ahmecse.github.io/CerealBench/assets/CerealBench_GPU.zip) · [GitHub](https://github.com/ahmecse/CerealBench)

This project turns a small-data clustering objective into a complete empirical paper. It compares five clustering configurations on 77 breakfast cereals, nine Min–Max-scaled nutritional features, and $k=6$:

1. $k$-means with random initialization (scikit-learn, Lloyd)
2. $k$-means++ (scikit-learn, Lloyd)
3. e-means with random initialization (FAISS 1.16.1 `NumpyEmeans`, default auto schedule)
4. o-means with its default configuration (audited NumPy CPU port of the reference at commit `9ecbf0c`; see transparency note)
5. agglomerative clustering with Ward linkage (scikit-learn), plus average/complete/single linkage sensitivity

## Deliverables

- **Paper (ICML 2026 preprint style):** [`paper/main.pdf`](paper/main.pdf) — 17 pages: 8-page main body, Broader Impact, references, and appendices with Ward/linkage dendrograms and the GPU verification protocol. A copy is at [`../CerealBench.pdf`](../CerealBench.pdf).
- **Overleaf source:** [`../CerealBench_Overleaf.zip`](../CerealBench_Overleaf.zip) — self-contained source with `icml2026.sty`, `icml2026.bst`, `forloop.sty`, `references.bib`, figures, and tables.
- **Project website:** <https://ahmecse.github.io/CerealBench/> (source in [`../docs/`](../docs/)).
- **Hierarchical plots:** [`figures/fig_ward_dendrogram.png`](figures/fig_ward_dendrogram.png), [`figures/fig_linkage_dendrograms.png`](figures/fig_linkage_dendrograms.png), high-resolution PNG, and PDFs alongside.
- **LaTeX source and generated tables:** [`paper/main.tex`](paper/main.tex), [`paper/tables/`](paper/tables/), [`paper/figures/`](paper/figures/).
- **Reproducible implementation:** [`src/cerealbench/`](src/cerealbench/), [`scripts/`](scripts/), [`tests/`](tests/).
- **Optional GPU reference runs:** [`gpu/README.md`](gpu/README.md), [`gpu/RUN_GPU_SERVER.md`](gpu/RUN_GPU_SERVER.md), and [`../CerealBench_GPU.zip`](../CerealBench_GPU.zip).
- **Protocol and audit notes:** [`notes/statistics_plan.md`](notes/statistics_plan.md), [`notes/omeans_port.md`](notes/omeans_port.md), [`notes/literature.md`](notes/literature.md).

## Headline results

Over 100 shared initializations (SSE recomputed from final labels):

| Method | SSE mean (SD) | Silhouette mean (SD) | Seed stability (ARI) | Runtime median (ms) |
|---|---:|---:|---:|---:|
| $k$-means (random) | 14.579 (1.297) | 0.249 (0.048) | 0.588 | 1.56 |
| $k$-means++ | 13.819 (0.979) | 0.278 (0.033) | 0.648 | 2.64 |
| e-means | 13.508 (0.647) | 0.286 (0.028) | 0.710 | 53.63 |
| o-means$^\dagger$ (CPU port) | 13.773 (1.124) | 0.267 (0.052) | 0.657 | 13.35 |
| **Ward** | **12.705** | **0.313** | deterministic | **0.79** |

- Ward is the strongest single-run baseline: lowest mean SSE, highest mean silhouette, highest subsample stability (0.761), and fastest measured implementation.
- e-means is the best stochastic method by mean SSE/silhouette and initialization stability, but its SSE/silhouette advantages over o-means and $k$-means++ are not significant after Holm correction.
- o-means$^\dagger$ beats Ward's SSE in 26/100 runs (the highest per-run rate among stochastic methods) but has the heaviest bad tail.
- With 5 runs, the probability of at least one run beating Ward's SSE is 0.786 (o-means$^\dagger$), 0.681 ($k$-means++), 0.449 (e-means), 0.230 ($k$-means random); with 20 runs, those probabilities are 0.999, 0.993, 0.926, and 0.681, respectively.
- Linkage matters: only Ward avoids singleton clusters here; complete linkage is second on SSE, single linkage is worst.

## Hierarchical part: readable dendrograms

The updated analysis in [`scripts/make_hierarchical_plots.py`](scripts/make_hierarchical_plots.py) derives the cut from the linkage matrix:

- **Ward dendrogram:** [PNG](figures/fig_ward_dendrogram.png) / [PDF](figures/fig_ward_dendrogram.pdf) / [high-resolution PNG](figures/ward_dendrogram_highres.png). All 77 cereal names are readable. The cut at **h = 1.886** is the midpoint between the merges that reduce the cluster count from seven to six and from six to five; it yields six clusters of sizes **22, 19, 17, 11, 5, 3**. Coloured branches lie entirely within a cluster; grey links merge clusters above the cut. The dendrogram assignments match scikit-learn's independent Ward implementation exactly (ARI = 1.000) and match the paper's linkage table (SSE 12.705, silhouette 0.313).
- **All four linkages:** [PNG](figures/fig_linkage_dendrograms.png) / [PDF](figures/fig_linkage_dendrograms.pdf). The long chains and singleton leaves of average, complete, and single linkage are visible and explain their worse SSE and silhouette; Ward is the only linkage with no singleton here.
- Machine-readable output: `results/hierarchical_assignments.csv` and `results/hierarchical_analysis.json`.

These plots are Appendix Figures 4 and 5 in the paper. No hard-coded cut line is used; the cut is computed from the data (`Z[-k,2]` / `Z[-k+1,2]`).

## Important transparency note: o-means is a CPU port

The reference o-means implementation in [`owlgebra-ai/faiss`](https://github.com/owlgebra-ai/faiss/tree/main/contrib/o_means) at commit `9ecbf0c2a2f4ca7a771b552badc145584b09e1a6` requires a CUDA tensor and Triton kernels. This host has no NVIDIA GPU, so the reference trainer cannot run here. We did **not** claim GPU results or silently substitute another algorithm.

Instead, `src/cerealbench/omeans_cpu.py` implements the reference training loop in NumPy for the exact-assignment regime. At $k=6$, the reference schedule yields $\mathrm{nlist}=\mathrm{nprobe}=6$, so every coarse cell and every centroid is scored; two-level search is exact here. The port reproduces the schedule, EMA updates, FP16 assignment, fixed-point sums, mass-based split revival, closing means, and table permutation, with documented deviations (NumPy RNG instead of PyTorch CPU generator; dense NumPy scoring instead of Triton). It refuses `nprobe < nlist`. See [`notes/omeans_port.md`](notes/omeans_port.md) and Appendix B of the paper.

All results marked o-means$^\dagger$ refer to this CPU port. Runtime numbers are for our single-threaded CPU harness and are not a comparison to the CUDA/Triton reference.

## GPU reference code and pending status

> **TODO — GPU verification pending:** the official GPU runs have not been completed yet. The code and wrappers are ready; GPU results, timings, and notes will be updated soon. No GPU numbers are claimed in this revision.

The complete unmodified official o-means trainer is vendored under [`gpu/o_means_ref/`](gpu/o_means_ref/) (commit `9ecbf0c`, MIT) with its original Triton kernels. Two runnable wrappers use the **same 77×9 data and the same shared initial centres** as the paper.

The fastest path uses the helper scripts:

```bash
# Linux server, from this directory, inside tmux:
bash gpu/setup_gpu_env.sh
source ~/.venvs/cerealbench-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=2      # choose a free GPU
bash gpu/run_all_gpu.sh
```

`setup_gpu_env.sh` picks Python 3.12 / 3.11 / 3.10 automatically. On Python 3.10/3.11 it installs [`gpu/requirements-py310.txt`](gpu/requirements-py310.txt) plus `torch==2.6.0+cu124`; on Python ≥3.12 it installs [`gpu/requirements-gpu.txt`](gpu/requirements-gpu.txt) plus current PyTorch (cu128 example). `run_all_gpu.sh` runs preflight, both GPU references (seeds 0–4), captures the environment, and packages results.

- Full server quickstart: [`gpu/RUN_GPU_SERVER.md`](gpu/RUN_GPU_SERVER.md)
- GPU guide and expectations: [`gpu/README.md`](gpu/README.md)
- Provenance and hashes: [`gpu/REFERENCE.md`](gpu/REFERENCE.md)
- Standalone bundle: [`../CerealBench_GPU.zip`](../CerealBench_GPU.zip)
- Outputs go to `results/gpu_omeans/` and `results/gpu_emeans/` (git-ignored), so GPU runs do not overwrite the CPU benchmark.
- The scripts check CUDA, PyTorch, Triton, and compute capability ≥ 8.0 before importing the reference code. At k=6, `nlist=nprobe=6`, so the o-means search is exact; the GPU run is an implementation check, not a large-k speed test.

## Reproducing CPU results from scratch

Requires Python 3.10+ (tested with 3.14.8). From this directory (PowerShell):

```powershell
uv venv .venv --python 3.14
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m unittest discover -s tests -p 'test_*.py' -v
.venv/Scripts/python.exe scripts/run_all.py
.venv/Scripts/python.exe scripts/verify_artifacts.py
```

`run_all.py` runs: 100-seed main benchmark → linkage → hierarchical dendrograms → 100 subsamples → missing-value sensitivity → 2x2 schedule ablation → epoch budget → $k$ sensitivity → o-means validation record → single-threaded runtime → statistical analysis → figures → LaTeX tables. `verify_artifacts.py` checks the output, PDF layout, citations, fonts, hierarchical assets, and GPU vendoring. See the generated `results/artifact_audit.txt` for the current count.

To rebuild the PDF (TinyTeX or a full TeX Live with `pdflatex` / `bibtex` on PATH):

```powershell
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The paper uses the official ICML 2026 style files in `paper/` (`icml2026.sty`, `icml2026.bst`, `forloop.sty`) in preprint mode. The Overleaf archive is the easiest route if you do not have a TeX installation.

## What was run

| Experiment | Design | Output |
|---|---|---|
| Main quality | 5 methods × 100 shared seeds; shared centers for random-init methods | `results/main_median.csv`, `main_labels_median.npz`, `main_summary.csv` |
| Linkage sensitivity | Ward, average, complete, single on primary data | `results/linkage.csv` |
| Stability | 100 random 62-row subsets; pairwise ARI on shared rows; ARI to full-data partition; 100-seed pairwise ARI | `results/subsample_stability.csv`, `seed_stability.csv`, `subsample_labels.npz` |
| Runtime | Each method in a fresh worker; 8 warmups + 120 fits; one thread; median/IQR | `results/runtime_raw.csv`, `runtime.csv` |
| Missing values | Median (primary), mean, complete-case (n=74); 50 seeds each | `results/missing_sensitivity_runs.csv`, `missing_sensitivity_summary.csv` |
| Schedule ablation | e-means vs o-means port × quality vs throughput; 100 shared seeds | `results/schedule_ablation.csv`, `schedule_ablation_tests.csv` |
| Epoch budget | Default e/o at T ∈ {1,2,5,10,20}; 30 shared seeds | `results/epoch_budget.csv` |
| $k$ sensitivity | k ∈ {3,4,5,6,8,10}; 30 shared seeds; exploratory | `results/k_sensitivity.csv` |
| Agreement/composition | Representative partitions (≈ median SSE) ARI/NMI; Ward raw profiles | `results/representative_agreement.csv`, `ward_cluster_profiles.csv` |
| Hierarchical dendrograms | Ward cut derived from linkage matrix (h=1.886, six clusters); all four linkages; scikit-learn ARI check | `figures/fig_ward_dendrogram.*`, `figures/fig_linkage_dendrograms.*`, `results/hierarchical_analysis.json`, `results/hierarchical_assignments.csv` |
| o-means validation | Schedule parity for T ∈ {1,2,5,10,20}; no-revival dense-limit audit | `results/omeans_validation.json` |
| GPU reference (optional) | Unmodified official o-means CUDA/Triton + FAISS e-means GPU wrappers; **not run on this CPU host** | `gpu/`, `scripts/run_gpu_omeans.py`, `scripts/run_gpu_emeans.py`, `../CerealBench_GPU.zip` |
| Artifact audit | Data, results, PDF, LaTeX log, citations, fonts, hierarchical assets, GPU vendoring | `results/artifact_audit.json`, `results/artifact_audit.txt` |

## Project layout

```
CerealBench/
├── data/cereal.csv                 # 77-row 80 Cereals table (SHA-256 in paper)
├── source/                         # original project objective + bibliography
├── src/cerealbench/
│   ├── data.py                     # loading, -1 sentinel handling, Min-Max scaling
│   ├── metrics.py                  # recomputed SSE, silhouette, ARI/NMI, stability
│   ├── methods.py                  # five configs + linkage fits; shared init
│   └── omeans_cpu.py               # audited NumPy CPU port of o-means
├── scripts/                        # experiment, analysis, figure, table, GPU, audit scripts
├── gpu/
│   ├── README.md                   # GPU setup and expected output
│   ├── RUN_GPU_SERVER.md           # exact Linux server quickstart
│   ├── REFERENCE.md                # pinned commit and SHA-256 of vendored files
│   ├── requirements-gpu.txt        # Python >=3.12 pins
│   ├── requirements-py310.txt      # Python 3.10/3.11 fallback pins
│   ├── setup_gpu_env.sh            # create/verify the GPU environment
│   ├── run_all_gpu.sh              # preflight + both runs + result archive
│   └── o_means_ref/                # unmodified official o-means CUDA/Triton package
├── tests/                          # unit/validation tests (23 tests)
├── results/                        # raw CSVs, manifests, labels, summaries
├── figures/                        # PNG/PDF previews incl. dendrograms
├── paper/
│   ├── main.tex, main.pdf          # ICML 2026 preprint-style manuscript
│   ├── icml2026.sty, icml2026.bst, forloop.sty
│   ├── references.bib
│   └── tables/, figures/           # generated
├── notes/                          # protocol, o-means audit, literature notes
├── vendor/                         # pinned reference repos (audit only)
├── requirements.txt                # pinned CPU dependencies
└── README.md
```

## Environment used for the reported numbers

- Windows 10 Pro, Intel Core i5-7300U (2 cores / 4 threads, 2.60 GHz), 8 GB RAM, no NVIDIA GPU
- Python 3.14.8, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.8.0, pandas 3.1.2, matplotlib 3.11.2, faiss-cpu 1.16.1
- One OpenMP/BLAS/FAISS thread for experiments and timings
- e-means: FAISS `NumpyEmeans` 1.16.1, `nepochs=5`, `batch_law="auto"` (resolves quality, B=1, 385 updates)
- o-means$^\dagger$: CPU port of `owlgebra-ai/faiss` commit `9ecbf0c`; default auto schedule at n=77 resolves throughput, B=8, 50 updates, nlist=nprobe=6
- k-means / k-means++: scikit-learn `KMeans`, `n_init=1`, Lloyd, `max_iter=300`, `tol=1e-4`
- Hierarchical: scikit-learn `AgglomerativeClustering`, Euclidean, $k=6$; dendrograms from SciPy `linkage` with data-derived cut heights
- GPU scripts: written for CUDA PyTorch + Triton, compute capability ≥8.0; not executed on the CPU-only host used for the reported numbers

## Data and license

The data are the 77-row Kaggle *80 Cereals* dataset by Chris Crawford, licensed CC BY-SA 3.0. The experiment uses the public mirror CSV:
`https://raw.githubusercontent.com/amalieshi/2022Q3_breakfast_cereal/main/cereal.csv`
with SHA-256 `2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f`. The release includes the data for reproducibility with attribution. Code in `src/` and `scripts/` is provided for research/reproduction use; the vendored FAISS/o-means sources retain their upstream MIT licenses (see `vendor/*/LICENSE` and `gpu/o_means_ref/LICENSE`).

## Citation

If you use this benchmark, cite the paper and the underlying methods/dataset. Use [`../CerealBench.bib`](../CerealBench.bib) or [`../CITATION.cff`](../CITATION.cff). The paper's cited-works bibliography is [`paper/references.bib`](paper/references.bib).
