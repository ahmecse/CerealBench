# CerealBench project website

Static GitHub Pages site served from `docs/` on the `main` branch of the public repository. The page is self-contained, responsive, and prints on three A4 pages.

## Files

- `index.html`: red-themed project page with the GitHub, GPU reference package, and data buttons; Figure 1 as the main result; the Overview; the main quality results, stability, configuration, GPU, and cluster-profile tables; Figures 2 to 4; and the footer.
- `styles.css`: self-contained Academic Project Page Template (Nerfies-derived) stylesheet. The accent is cardinal red `#8C1D40`; no external CDN is required.
- `assets/`: the GPU reference package (`CerealBench_GPU.zip`) and the four 300 dpi figures used on the page.

The page intentionally carries no manuscript, report, PDF, LaTeX archive, or BibTeX download.

## Current content

- Full title: **CerealBench: An Empirical Comparison of k-means, e-means, o-means, and Hierarchical Clustering on Small Tabular Data**.
- Short name (hero highlight): **CerealBench: k-means vs. e-means, o-means, and Hierarchical Clustering**.
- Main result: Ward has the lowest SSE (12.705) and highest silhouette (0.313); e-means is the strongest randomized method on mean SSE (13.508), silhouette (0.286), and seed stability (0.710).
- Code: https://github.com/ahmecse/CerealBench
- GPU reference package: `assets/CerealBench_GPU.zip` with five-seed rows, logs, environment, and compatibility note. Host: NVIDIA GeForce RTX 4060 Ti (8 GB), WSL2.
- Data: linked to `data/cereal.csv` in the GitHub repository.

## Local preview

Open `docs/index.html`, or run:

```bash
python -m http.server 8000 -d docs
```
