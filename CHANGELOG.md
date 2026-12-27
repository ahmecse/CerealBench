# Changelog

All notable changes to CerealBench are recorded here. The format follows Keep a Changelog and the project uses semantic versioning for the software package.

## [3.3.0] - 2026-12-27

### Added

- Final Statistical Analysis project report at `docs/assets/CerealBench_DUT_Report_v9.pdf` (17 pages) and its complete source ZIP at `docs/assets/CerealBench_DUT_Report_v9.zip`.
- Project report action button on the project page and report links in the abstract page footer and README.
- Kaggle 80 Cereals provenance in the project overview and abstract page, with the final 250-word abstract including the Kaggle dataset clause and verified statistical wording.

### Changed

- Project page overview and one-page abstract PDF updated to match the v9 report abstract.
- Project page action row now covers GitHub, Abstract (1 page), Project report (PDF), Data CSV, BibTeX, and the GPU reference package.
- Version bumped to 3.3.0.
- Repository audit updated to allow the final v9 report assets while keeping legacy report archives out.

## [3.2.0] - 2026-12-27

### Added

- Single-page abstract at `docs/abstract.html` with the role-coded abstract card, keywords, and five key references.
- One-page abstract PDF at `docs/assets/CerealBench_Abstract.pdf`.
- BibTeX citation file `docs/assets/CerealBench.bib`, a BibTeX action button on the project page, and a Citation block.
- Key References section on the project page and abstract page with five entries: o-means, k-means, k-means++, e-means, and Ward linkage.

### Changed

- Project page actions now cover GitHub, Abstract (1 page), Data CSV, BibTeX, and the GPU reference package.
- Project page print preview updated; abstract page prints on one A4 page.
- Version bumped to 3.2.0.

## [3.1.0] - 2026-12-27

### Changed

- Finalized the full title everywhere: **CerealBench: An Empirical Comparison of k-means, e-means, o-means, and Hierarchical Clustering on Small Tabular Data**.
- Added the recommended short name as the GitHub, project-page, and README highlight: **CerealBench: k-means vs. e-means, o-means, and Hierarchical Clustering**.
- Project page hero now shows the full title with the CerealBench brand highlighted in cardinal red, and the short name in the eyebrow.
- README, CITATION.cff, pyproject.toml, docs/README.md, and repository audit updated to the final full and short titles.

## [3.0.0] - 2026-12-27

### Changed

- Repository is now code-first: it ships the implementation, data, tests, experiment scripts, GPU reference sources, and reproducibility packages only. Manuscript, report, PDF, LaTeX, BibTeX, and paper artifact folders are no longer part of the GitHub repository or project page.
- Project page redesigned with a cardinal red academic theme (`#8C1D40`), GitHub, GPU reference package, and data buttons, and no report download links.
- Project page overview and takeaways aligned with the verified evidence: Ward leads all primary single-run criteria; e-means is the strongest randomized method on mean SSE, silhouette, and seed stability; o-means is more variable than e-means and k-means++; full-data agreement is highest for k-means++.
- README and documentation rewritten around installation, implementation, testing, and reproduction.
- `CITATION.cff` now describes the software release only.

### Added

- `scripts/verify_repo.py` and `scripts/verify_artifacts.py` audits for the code-only repository and pinned reproducibility inputs.
- `docs/README.md` and README sections covering every experiment script and output.

### Removed

- Report and manuscript archives from the public repository and website assets.
- BibTeX download and copy widget from the project page.

## [2.1.0] - 2026-12-26

### Added

- GPU reference verification: 5 seeds with official o-means CUDA/Triton and FAISS GPU e-means on an RTX 4060 Ti.
- FAISS 1.16.1 compatibility shim for `_SPLIT_EPSILON` in `scripts/run_gpu_omeans.py`.
- Full analysis pipeline: pairwise tests, batch-law ablation, schedule and missing-value sensitivity, cluster profiles.

### Changed

- Repository restructured to an industry-standard `src/`, `tests/`, `scripts/`, `gpu/`, `data/`, `docs/` layout.

## [2.0.0] - 2026-12-25

### Added

- Initial public release: benchmark package, 100-seed CPU results pipeline, hierarchical dendrograms, tests, and GPU wrapper code.
