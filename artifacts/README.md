# Artifacts

This directory holds the released paper artifacts.

| File | Description |
|---|---|
| `CerealBench_ICML2027.zip` | Full LaTeX project: `main.tex`, official ICML 2027 style and bibliography files, `references.bib`, four vector figures, 11 tables, and the compiled paper PDF. |
| `CerealBench.pdf` | Compiled paper, 15 pages, no appendix. |
| `CerealBench.bib` | BibTeX entry for the paper plus the cited works. |

The website copies live in `docs/assets/` and are what GitHub Pages serves.

## Rebuild

```bash
cd artifacts/CerealBench_ICML2027
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The released ZIP already includes `main.pdf`, so no local TeX installation is needed to read the paper.
