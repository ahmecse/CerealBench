# CerealBench project website

Static GitHub Pages site served from `docs/` on the `main` branch of the public repository. The page fits within two printed pages.

## Files

- `index.html`: project page (reported results, Ward and linkage figures, GPU reference check, downloads, citation)
- `styles.css`, `script.js`: responsive light and dark theme; no external fonts or CDNs
- `assets/`: paper PDF, full LaTeX project ZIP, GPU package, BibTeX, and the two figures used on the page

## Current content

- Paper: ICML 2027 format, 8-page main body, no appendix; Impact Statement, AI Disclosure Statement, and references follow. PDF: `assets/CerealBench.pdf`.
- Full LaTeX source: `assets/CerealBench_ICML2027.zip` (main.tex, icml2027 styles, bibliography, four figures, six tables, compiled PDF).
- GPU package: `assets/CerealBench_GPU.zip` with the completed five-seed rows, logs, environment, and compatibility note. Host: NVIDIA GeForce RTX 4060 Ti (8 GB), WSL2.
- BibTeX: `assets/CerealBench.bib`.

## Local preview

Open `docs/index.html`, or run:

```bash
python -m http.server 8000 -d docs
```
