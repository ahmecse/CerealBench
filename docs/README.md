# CerealBench project website

Static GitHub Pages site for CerealBench, served from `docs/` on the `main` branch.

## Files

- `index.html` — single-page project site (abstract, pipeline diagram, results, hierarchy, artifacts, GPU pending status, citation)
- `styles.css`, `script.js` — self-contained responsive theme (no external fonts or CDNs)
- `assets/` — downloadable paper PDF, Overleaf source, GPU bundle, BibTeX, figures, and the Archify pipeline diagram

## Source of assets

`CerealBench.pdf`, `figures/`, `CerealBench_Overleaf.zip`, `CerealBench_GPU.zip`, and `CerealBench.bib` are mirrored from the repository root / `CerealBench/`. Regenerate the PDF from `CerealBench/paper/` and refresh these mirrors after a paper change.

## Local preview

Open `docs/index.html` directly, or run a quick static server:

```bash
python -m http.server 8000 -d docs
```

The pipeline diagram is generated with Archify from source-backed repository evidence; `assets/pipeline.html` is the interactive viewer and `assets/fig_pipeline.svg` is the embedded static version.
