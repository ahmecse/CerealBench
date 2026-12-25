# CerealBench project website

Static GitHub Pages site served from `docs/` on the `main` branch of the public repository.

## Files

- `index.html`: project page (abstract, workflow diagram, CPU results, GPU reference check, hierarchy, artifacts, citation)
- `styles.css`, `script.js`: responsive light and dark theme; no external fonts or CDNs
- `assets/`: paper PDF, Overleaf source, GPU package with completed results, BibTeX, figures, and the Archify workflow diagram

## Current content

- Paper: 14 pages, ICML 2026 preprint style. API: `assets/CerealBench.pdf`.
- Overleaf source: `assets/CerealBench_Overleaf.zip`.
- GPU package: `assets/CerealBench_GPU.zip`, including the completed five-seed o-means and e-means rows, logs, environment, and compatibility note.
- GPU host: NVIDIA GeForce RTX 4060 Ti (8 GB), WSL2, Python 3.12.3, PyTorch 2.11.0+cu128, CUDA 12.8, Triton 3.6.0, faiss-cpu 1.16.1.
- Raw evidence: `CerealBench/results/gpu_*` and `CerealBench/notes/gpu_verification.md`.

## Local preview

Open `docs/index.html`, or run:

```bash
python -m http.server 8000 -d docs
```

The workflow diagram is generated with Archify from repository evidence. `assets/pipeline.html` is the interactive viewer and `assets/fig_pipeline.svg` is the image embedded on the page and README.
