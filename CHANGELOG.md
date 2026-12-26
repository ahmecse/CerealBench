# Changelog

All notable changes to CerealBench are recorded here. The format follows Keep a Changelog and the project uses semantic versioning for the software package.

## [2.1.0] - 2026-12-26

### Added

- ICML 2027 paper: "CerealBench: An Empirical Comparison of k-means, e-means, o-means, and Hierarchical Clustering in Small Benchmark Data" (15 pages, no appendix).
- Full LaTeX project in `artifacts/CerealBench_ICML2027.zip`, rendered PDF, and BibTeX.
- GPU reference verification: 5 seeds, official o-means CUDA/Triton and FAISS GPU e-means on an RTX 4060 Ti.
- FAISS 1.16.1 compatibility shim for `_SPLIT_EPSILON` in `scripts/run_gpu_omeans.py`.
- New Results analysis: Comparison Overview, pairwise tests, schedule and sensitivity tables.
- Academic-style project page (Academic Project Page Template, Nerfies style) with two-page print length.

### Changed

- Repository restructured to an industry-standard `src/`, `tests/`, `scripts/`, `gpu/`, `data/`, `docs/`, `artifacts/` layout.
- `pyproject.toml`, CI workflow, issue and pull request templates, license, contribution and security policies added.
- Ward dendrogram regenerated as a vertical portrait figure (root at top, labels at bottom) at 300 dpi and vector PDF.

## [2.0.0] - 2026-12-25

### Added

- Initial public release: benchmark package, 100-seed CPU results, hierarchical dendrograms, tests, and GPU wrapper code.
