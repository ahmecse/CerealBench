# CerealBench project website

Static GitHub Pages site served from `docs/` on the `main` branch of the public repository. The site is self-contained and needs no external CDN.

## Files

- `index.html`: red-themed project page with six actions: **GitHub**, **Abstract (1 page)**, **Project report (PDF)**, **Data CSV**, **BibTeX**, and **GPU reference package**. It contains the main result figures, the overview, results tables, **Key References** (five entries), the **Citation** block, and the footer.
- `abstract.html`: standalone single-page abstract with the red abstract card, keywords, and the same five key references. It prints on one A4 page and links the final Statistical Analysis project report.
- `styles.css`: self-contained Academic Project Page Template (Nerfies-derived) stylesheet. Accent colour is cardinal red `#8C1D40`; citation links use green `#1B5E3C`.
- `assets/`:
  - `CerealBench_Abstract.pdf`: one-page abstract PDF, 0 warnings, 0 overfull boxes.
  - `CerealBench.bib`: BibTeX citation for the software release and project page.
  - `CerealBench_DUT_Report_v9.pdf`: final 17-page Statistical Analysis project report, including the DUT Chinese cover, the Chinese basic-information page, and the 15-page English report body.
  - `CerealBench_DUT_Report_v9.zip`: complete report source ZIP with front matter, body source, figures, tables, references, and build script.
  - `CerealBench_GPU.zip`: GPU reference package with five-seed rows, logs, environment and compatibility note.
  - `fig_quality.png`, `fig_stability_schedule.png`, `fig_ward_dendrogram.png`, `fig_linkage_dendrograms.png`: 300 dpi page figures.

## Titles

- Full title: **CerealBench: An Empirical Comparison of k-means, e-means, o-means, and Hierarchical Clustering on Small Tabular Data**
- Short name / highlight: **CerealBench: k-means vs. e-means, o-means, and Hierarchical Clustering**

## Key references (maximum five)

1. o-means: Bajaj, Nupur, and Garg (2026), GitHub reference commit `9ecbf0c`.
2. k-means: Lloyd (1982), IEEE Transactions on Information Theory.
3. k-means++: Arthur and Vassilvitskii (2007), SODA.
4. e-means: Bessa et al. (2026), arXiv:2611.09501.
5. Ward linkage: Ward (1963), Journal of the American Statistical Association.

## Local preview

Open `docs/index.html` or `docs/abstract.html`, or run:

```bash
python -m http.server 8000 -d docs
```
