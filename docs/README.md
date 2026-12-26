# CerealBench project website

Static GitHub Pages site served from `docs/` on the `main` branch of the public repository. The page fits within two printed pages.

## Files

- `index.html`: academic-style project page (title, authors, link buttons, teaser figure, abstract, results, Ward and linkage figures, GPU check, citation, downloads)
- `styles.css`, `script.js`: Academic Project Page Template style (Nerfies-derived), self-contained; no external CDN required
- `assets/`: paper PDF, full LaTeX project ZIP, GPU package, BibTeX, and the two figures used on the page

## Current content

- Paper: ICML 2027 format, 15 pages, no appendix; all tables and figures are in the numbered main body, followed by the Impact Statement, AI Disclosure Statement, and references. PDF: `assets/CerealBench.pdf`.
- Full LaTeX source: `assets/CerealBench_ICML2027.zip` (main.tex, icml2027 styles, bibliography, four figures, 14 tables, compiled PDF).
- GPU package: `assets/CerealBench_GPU.zip` with the completed five-seed rows, logs, environment, and compatibility note. Host: NVIDIA GeForce RTX 4060 Ti (8 GB), WSL2.
- BibTeX: `assets/CerealBench.bib`.

## Local preview

Open `docs/index.html`, or run:

```bash
python -m http.server 8000 -d docs
```
