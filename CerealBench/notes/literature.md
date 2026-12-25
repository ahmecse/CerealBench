# Literature and source verification notes

All bibliography entries in `paper/references.bib` were checked against a
publisher/Crossref record, arXiv, JMLR/PMLR, or the cited repository during
December 2026. This file records the non-obvious checks and caveats.

## Core methods

- **e-means**: arXiv:2611.09501 (v1, submitted 2026-11-06). Title: *e-means:
  outperforming k-means (in one-tenth the epochs)*. arXiv lists eight
  authors: Swann Bessa, Pierre-Emmanuel Mazaré, Gergely Szilvasy, Loic
  Cabannes, Hugo Touvron, David Picard, Matthijs Douze, Hervé Jégou. The
  original project bibliography omitted Cabannes; our entry corrects this.
  The abstract claims lower loss than Lloyd k-means at 25 epochs after
  0.7-1.6 epochs on a wide array of embedding datasets, with 12-102x GPU
  wall-clock speedups, and frequently beating k-means++. These are
  large-scale claims and are cited as such; our n=77 benchmark tests
  out-of-regime defaults and does not contradict them. Project page:
  `https://e-means.github.io/`; official code:
  `https://github.com/facebookresearch/faiss/tree/main/contrib/e_means`;
  the page recommends FAISS 1.16.1, which is the version pinned here.
- The e-means project page lists seven authors in its BibTeX snippet, while
  the arXiv record lists eight (including Loic Cabannes); our entry follows
  the arXiv record. The page's illustrative speed numbers (17-32x GPU,
  8-12x CPU vs. baselines) differ from the paper abstract's 12-102x range
  because they refer to different comparisons; the paper abstract is cited
  in the manuscript.
- **o-means**: `owlgebra-ai/faiss`, `contrib/o_means`, commit
  `9ecbf0c2a2f4ca7a771b552badc145584b09e1a6` (2026-11-13). README title is
  *o-means: e-means with a two-level assignment*. Authors as credited by
  secondary project records: Rahul Bajaj, Jaya Nupur, Anuj Garg. The README
  reports a geometric-mean 4.49x speedup over e-means at matched error on
  eight held-out large datasets on one RTX 5090, with k from 8,192 to
  65,536 and n from 240,372 to 10M. It explicitly recommends e-means for
  CPU or k <= about 2,000. Our benchmark uses k=6, where nlist=nprobe=6,
  so every cell and every centroid is searched. We do not claim to test the
  large-k speedup.
- **Faiss**: Crossref DOI 10.1109/TBDATA.2025.3618474, IEEE Transactions on
  Big Data 12(2):346-361, 2026. Verified title/authors/volume/pages.
- **k-means++**: Arthur & Vassilvitskii, SODA 2007, pp. 1027-1035. The
  bibliographic record has no reliable DOI; we cite the proceedings pages
  without a DOI. The k-means++ seeding used in the experiments is
  scikit-learn's implementation.
- **Lloyd (1982)**, **Ward (1963)**, **Murtagh & Legendre (2014)**,
  **Fränti & Sieranoja (2019)**, **Pedregosa et al. (2011)**: metadata
  checked; DOIs/pages match.
- **scikit-learn**: JMLR 12:2825-2830, 2011. Pinned experimental version
  1.8.0.

## Validation and stability

- Rousseeuw (1987), *Silhouettes*, J. Comput. Appl. Math. 20:53-65, DOI
  10.1016/0377-0427(87)90125-7.
- Hubert & Arabie (1985), *Comparing partitions*, J. Classification
  2(1):193-218, DOI 10.1007/BF01908075.
- Vinh, Epps & Bailey (2010), *Information theoretic measures for clusterings
  comparison*, JMLR 11(95):2837-2854 (verified on jmlr.org; no DOI).
- von Luxburg (2010), *Clustering stability: an overview*, Foundations and
  Trends in ML 2(3):235-274, DOI 10.1561/2200000008.
- Hennig (2007), *Cluster-wise assessment of cluster stability*, CSDA
  52(1):258-271, DOI 10.1016/j.csda.2006.11.025.
- Ben-Hur, Elisseeff & Guyon (2002), *A stability based method for discovering
  structure in clustered data*, PSB 2002, pp. 6-17,
  DOI 10.1142/9789812799623_0002.
- Holm (1979), *A simple sequentially rejective multiple test procedure*,
  Scandinavian Journal of Statistics 6(2):65-70; no DOI in Crossref, JSTOR
  stable/4615733 supplied.
- Efron & Tibshirani (1993), *An Introduction to the Bootstrap*, Chapman &
  Hall; DOI 10.1201/9780429246593 resolves (Crossref lists a 1994 online
  date; the book is 1993).
- Milligan & Cooper (1985), *An examination of procedures for determining
  the number of clusters in a data set*, Psychometrika 50(2):159-179,
  DOI 10.1007/BF02294245.
- Steinley (2006), *K-means clustering: a half-century synthesis*, British
  Journal of Mathematical and Statistical Psychology 59(1):1-34,
  DOI 10.1348/000711005X48266.

## Dataset and template

- 80 Cereals on Kaggle: `https://www.kaggle.com/datasets/crawford/80-cereals`,
  credited to Chris Crawford, 2018; license CC BY-SA 3.0 as recorded by the
  public mirror's README. Mirror used:
  `https://raw.githubusercontent.com/amalieshi/2022Q3_breakfast_cereal/main/cereal.csv`.
  The mirror README credits Petra Isenberg, Pierre Dragicevic and Yvonne
  Jansen for gathering/cleaning the original data. SHA-256:
  `2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f`.
- Paper formatting: `paper/main.tex` uses the official ICML 2026 style files
  (`icml2026.sty`, version 2025-10-29, and `icml2026.bst`) in `[preprint]`
  mode. The style files are bundled in `paper/` and in the Overleaf archive;
  no acceptance is claimed.

## Claims we avoid

- We do not claim e-means or o-means are generally worse than Ward; we say
  that on this 77-row, d=9, k=6 table their default configurations are not
  better on average.
- We do not claim a reliable SSE win of e-means over o-means or k-means++;
  after Holm correction those pairwise differences are not significant.
- We do not claim o-means runtime reflects the CUDA/Triton reference; the
  paper explicitly labels the port and scopes the runtime result.
- We do not treat ARI/NMI against another method as accuracy or as a label
  ground truth.
- We do not present the k-sensitivity, epoch-budget or restart analyses as
  confirmatory; they are labelled exploratory/descriptive.
