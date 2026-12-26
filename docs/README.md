# CerealBench project website

Static GitHub Pages site served from `docs/` on the `main` branch of the public repository. The page fits within two printed pages.

## Files

- `index.html`: academic-style project page with Figure 1 as the teaser, abstract, Table 3 (main results plus takeaway), Figure 2 (stability and schedule), Table 2 (compared configurations), Figures 3 and 4 (Ward and all four linkages), Table 11 (GPU verification plus compatibility note), Table 10 (simplified cluster profiles), BibTeX and footer
- `styles.css`, `script.js`: Academic Project Page Template style (Nerfies-derived), self-contained; no external CDN required; print layout fits three A4 pages
- `assets/`: paper PDF, full LaTeX project ZIP, GPU package, BibTeX, and the two figures used on the page

## Current content

- Paper: ICML 2027 format, 15 pages, no appendix; all tables and figures are in the numbered main body, followed by the Impact Statement, AI Disclosure Statement, and references. PDF: `assets/CerealBench.pdf`.
- Full LaTeX source: `assets/CerealBench_ICML2027.zip` (main.tex, icml2027 styles, bibliography, four figures, 11 tables, compiled PDF).
- GPU package: `assets/CerealBench_GPU.zip` with the completed five-seed rows, logs, environment, and compatibility note. Host: NVIDIA GeForce RTX 4060 Ti (8 GB), WSL2.
- BibTeX: `assets/CerealBench.bib`.

## Local preview

Open `docs/index.html`, or run:

```bash
python -m http.server 8000 -d docs
```
