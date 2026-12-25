# CerealBench

A reproducible benchmark on 77 breakfast cereals and nine Min-Max-scaled nutritional features. It compares k-means, k-means++, e-means, o-means, and Ward linkage at k = 6.

[Project website](https://ahmecse.github.io/CerealBench/) · [GitHub repository](https://github.com/ahmecse/CerealBench) · [Paper](paper/main.pdf) · [Overleaf source](../CerealBench_Overleaf.zip) · [GPU package](../CerealBench_GPU.zip)

## Status

- CPU benchmark: complete. 100 seeds per method, 100 subsamples, 24 tests (23 original plus 1 GPU compatibility test).
- Official GPU reference check: complete. o-means CUDA/Triton and FAISS GPU e-means on seeds 0 to 4, NVIDIA GeForce RTX 4060 Ti (8 GB), WSL2, Python 3.12.3, PyTorch 2.11.0+cu128, CUDA 12.8, Triton 3.6.0, faiss-cpu 1.16.1.
- Paper: 14 pages, ICML 2026 preprint style. GPU results are in Appendix F.
- Next optional work: large-k GPU stress test. At k = 6, nlist = nprobe = 6, so the o-means search is exact.

## Main CPU results

100 shared initializations; SSE recomputed from final labels. o-means (CPU port) uses the audited NumPy port.

| Method | SSE mean (SD) | Silhouette mean (SD) | Seed stability (ARI) | CPU median (ms) |
|---|---:|---:|---:|---:|
| k-means (random) | 14.579 (1.297) | 0.249 (0.048) | 0.588 | 1.56 |
| k-means++ | 13.819 (0.979) | 0.278 (0.033) | 0.648 | 2.64 |
| e-means | 13.508 (0.647) | 0.286 (0.028) | 0.710 | 53.63 |
| o-means (CPU port) | 13.773 (1.124) | 0.267 (0.052) | 0.657 | 13.35 |
| Ward | 12.705 | 0.313 | deterministic | 0.79 |

Ward has the lowest mean SSE and highest mean silhouette. e-means has the lowest stochastic mean SSE and highest seed stability. After Holm correction, e-means' SSE and silhouette differences from o-means and k-means++ are not significant. o-means beats Ward's SSE in 26/100 CPU runs and has the heaviest bad tail. Ward is the only linkage without singleton clusters.

## GPU reference check

Five shared seeds (0 to 4), same 77 x 9 matrix and shared initial rows. All ten GPU runs returned six non-empty clusters.

| Run | Mean SSE (SD) | Mean silhouette (SD) | SSE range | Ward-beating seeds |
|---|---:|---:|---|---:|
| GPU o-means | 14.095 (0.609) | 0.263 (0.041) | 13.399 to 15.021 | 0/5 |
| CPU port o-means, same seeds | 13.835 (1.556) | 0.269 (0.068) | 12.486 to 16.355 | 0/5 |
| GPU e-means | 13.101 (0.506) | 0.297 (0.016) | 12.457 to 13.809 | 1/5 |
| CPU port e-means, same seeds | 13.201 (0.819) | 0.277 (0.050) | 12.457 to 14.217 | 1/5 |
| Ward | 12.705 | 0.313 | 12.705 | 0/5 |

These are descriptive five-seed results; the 100-seed CPU results remain the primary evidence. Per-seed values are in `results/gpu_comparison.csv`. Raw rows, manifests, environment, and logs are in `results/gpu_omeans/`, `results/gpu_emeans/`, and `results/gpu_logs/`. See `notes/gpu_verification.md` for the full report.

FAISS 1.16.1 no longer exports `_SPLIT_EPSILON`, which the pinned o-means reference imports. The run restored the pinned value `1e-4` from commit `9ecbf0c` before import. `scripts/run_gpu_omeans.py` now applies this shim automatically and logs it. The vendored reference files are unchanged.

## Hierarchical analysis

`scripts/make_hierarchical_plots.py` derives the cut from the linkage matrix. Ward cut h = 1.886 gives six clusters of sizes 22, 19, 17, 11, 5, 3, SSE 12.705, silhouette 0.313. The assignments match scikit-learn's Ward partition exactly (ARI = 1.000). Only Ward avoids singleton clusters. Outputs:

- `figures/fig_ward_dendrogram.png`, `.pdf`, and `figures/ward_dendrogram_highres.png`
- `figures/fig_linkage_dendrograms.png`, `.pdf` (Ward, average, complete, single)
- `results/hierarchical_analysis.json`, `results/hierarchical_assignments.csv`

The paper includes the Ward dendrogram as Figure 3 in Appendix D. The linkage comparison is in the repository figures and on the project website.

## Paper and artifacts

- `paper/main.pdf`: 14-page ICML 2026 preprint-style paper. Title page lists author, affiliation, code repository, and project page.
- `paper/main.tex`, `paper/icml2026.sty`, `paper/icml2026.bst`, `paper/forloop.sty`, `paper/references.bib`
- `../CerealBench_Overleaf.zip`: self-contained Overleaf source (main.tex, style files, bibliography, three figures, six tables, prebuilt bbl and PDF)
- `../CerealBench_GPU.zip`: data, code, official GPU reference, setup and run scripts, compatibility shim, completed results and logs
- `../CerealBench.bib`, `../CITATION.cff`: citation metadata

The paper reports CPU results in the main text and the five-seed GPU reference check in Appendix F. It states the GPU host, schedule fields, compatibility change, and limits.

## Reproduce the CPU benchmark

Requires Python 3.10+ (tested with 3.14.8). From this directory:

```powershell
uv venv .venv --python 3.14
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
.venv/Scripts/python.exe -m unittest discover -s tests -p 'test_*.py' -v
.venv/Scripts/python.exe scripts/run_all.py
.venv/Scripts/python.exe scripts/verify_artifacts.py
```

On Linux or macOS use `.venv/bin/python`.

## Reproduce the GPU check

Full server commands are in `gpu/RUN_GPU_SERVER.md`. The helper scripts support Python 3.12 or newer and a Python 3.10/3.11 fallback.

```bash
bash gpu/setup_gpu_env.sh
source ~/.venvs/cerealbench-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=0
bash gpu/run_all_gpu.sh
```

The completed run used Python 3.12.3 and torch 2.11.0+cu128. The Python 3.10/3.11 path uses `gpu/requirements-py310.txt` and torch 2.6.0+cu124. The runner restores `_SPLIT_EPSILON = 1e-4` for FAISS 1.16.1 before importing o-means.

## Experiment summary

| Experiment | Design | Output |
|---|---|---|
| Main quality | 5 methods, 100 shared seeds, shared starts for random-init methods | `results/main_median.csv`, `main_labels_median.npz`, `main_summary.csv` |
| Linkage sensitivity | Ward, average, complete, single | `results/linkage.csv` |
| Stability | 100 random 62-row subsets; 100-seed pairwise ARI | `results/subsample_stability.csv`, `seed_stability.csv` |
| Runtime | Fresh worker per method; 8 warm-ups, 120 fits; one thread | `results/runtime_raw.csv`, `runtime.csv` |
| Missing values | Median, mean, complete-case (n = 74); 50 seeds | `results/missing_sensitivity_summary.csv` |
| Schedule ablation | e-means vs o-means port, quality vs throughput; 100 seeds | `results/schedule_ablation.csv`, `schedule_ablation_tests.csv` |
| Epoch budget | T in {1, 2, 5, 10, 20}; 30 seeds | `results/epoch_budget.csv` |
| k sensitivity | k in {3, 4, 5, 6, 8, 10}; 30 seeds | `results/k_sensitivity.csv` |
| Agreement and profiles | Representative partitions; Ward raw profiles | `results/representative_agreement.csv`, `ward_cluster_profiles.csv` |
| Hierarchical dendrograms | Ward cut h = 1.886; four linkages; ARI check | `figures/fig_ward_dendrogram.*`, `figures/fig_linkage_dendrograms.*`, `results/hierarchical_analysis.json` |
| o-means validation | Schedule parity; no-revival dense-limit audit | `results/omeans_validation.json` |
| GPU reference | Official o-means CUDA/Triton and FAISS GPU e-means; seeds 0 to 4 | `results/gpu_omeans/`, `results/gpu_emeans/`, `results/gpu_logs/`, `notes/gpu_verification.md` |
| Artifact audit | Data, results, PDF, citations, fonts, hierarchical assets, GPU vendoring | `results/artifact_audit.json`, `results/artifact_audit.txt` |

## Data and license

Data: 80 Cereals by Chris Crawford, CC BY-SA 3.0, from the public mirror documented in Appendix A. CSV SHA-256: `2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f`. Vendored o-means files retain the upstream MIT license. ICML 2026 style files retain their original terms. This is a preprint; ICML acceptance is not claimed.

## Citation

Use `../CerealBench.bib` or `../CITATION.cff`. The manuscript's cited works are in `paper/references.bib`.
