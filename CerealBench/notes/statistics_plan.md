# CerealBench analysis plan (implemented in `scripts/analyze_results.py`)

The benchmark is a fixed-data comparison: n=77 cereals, d=9, k=6. Repeated
seeds are repeated algorithm runs on the same data. Accordingly, p-values
describe consistency across initializations conditional on this dataset;
they are not a sample of datasets and do not support population-level
generalisation claims. Conclusions are limited to this small-data setting.

## Primary outcomes

1. **Within-cluster SSE**, recomputed from final hard labels and recomputed
   cluster means (never library inertia). Lower is better.
2. **Mean Euclidean silhouette** (singletons score 0). Higher is better.
3. **Cluster sizes** (counts, minimum, number of non-empty clusters).
4. **Pairwise agreement** (ARI and arithmetic-mean NMI) between
   representative partitions, and between full/subset fits.
5. **Seed stability** (mean pairwise ARI over 100 runs), **subsample
   stability** (mean pairwise ARI over 100 80.5% subsets on shared in-bag
   rows), **full-data agreement** (mean ARI of each subset fit vs the
   full-data seed-0 partition on in-bag rows).
6. **Runtime** (median and IQR of warm, single-threaded fits on the CPU
   harness; scoped to implementation/hardware).

## Design

- 100 seeds, 0..99, for the five primary configurations.
- Shared initial centres for k-means (random), e-means, and o-means: the
  same six rows for a given seed, drawn with
  `RandomState(seed).permutation(n)[:6]`.
- k-means++ uses standard k-means++ seeding with `random_state=seed`.
- Ward and linkage ablations are deterministic.
- Primary preprocessing: median imputation of -1 sentinels in 4 cells
  (3 rows), then Min-Max scaling to [0,1].
- Pre-specified sensitivity: mean imputation and complete-case analysis
  (n=74, rescaled); 50 seeds per scenario.
- Subsample design: 100 subsets of 62 rows drawn without replacement with
  `RandomState(2026)`; stochastic fits use seed 0 inside every subset to
  isolate data perturbation. All comparisons are on shared in-bag rows
  (mean intersection 49.9, range 47..55). 4950 pairs per method.
- Representative partition: the stochastic run whose SSE is closest to that
  method's median. (Seeds 4, 25, 15, 24 for k-means random, k-means++,
  e-means, o-means; Ward's single partition.)

## Inference

- Two-sided tests. SSE and silhouette are separate families of 10 pairs (5
  methods); Holm adjustment is applied within each family.
- Shared-init pairs (kmeans_random, emeans, omeans): paired Wilcoxon
  signed-rank; effect = matched-pairs rank-biserial.
- Any pair involving kmeans_pp: Mann-Whitney U (not paired, since seeding is
  not shared); effect = rank-biserial.
- Method vs Ward: one-sample Wilcoxon signed-rank on run-minus-Ward
  differences; effect = matched-pairs rank-biserial. Ward is fixed and
  deterministic; these tests quantify consistency of signs across runs.
- 95% CIs for full-data means: 10,000 bootstrap resamples of runs.
- 95% CIs for stability/agreement: 2,000 resamples over runs (seed stability)
  or subsets (subsample/full). Pairwise-ARI bootstrap resamples the set of
  subsamples and recomputes the mean over ordered off-diagonal pairs.
- Stability estimates are not tested with p-values: pairwise ARI entries are
  strongly dependent. Report means and bootstrap intervals.

## Follow-up analyses (labelled as ablation/exploratory)

- **2x2 schedule ablation**: e-means vs o-means port x quality vs throughput,
  100 shared seeds. Four planned paired contrasts, Wilcoxon + Holm.
- **Epoch budget**: T in {1,2,5,10,20}; 30 shared seeds; default laws
  re-resolved at each T.
- **k sensitivity**: k in {3,4,5,6,8,10}; 30 shared seeds; fixed k=6 remains
  the pre-specified primary setting.
- **Restart budget**: exact retrospective expectation of the minimum SSE of
  N runs sampled without replacement from the 100 observed runs, and
  probability of at least one run with SSE below Ward's fixed 12.705. These
  are descriptive re-analyses of observed runs, not prospective guarantees.

## Missing-data and pseudo-replication cautions

- Absolute SSE is not comparable across median/mean/complete-case scenarios
  because the matrix/scaling changes; compare methods within a row.
- The 100 seeds are not 100 independent datasets; tests are conditional.
- No ground-truth labels: SSE and silhouette measure geometry; ARI and NMI
  measure agreement. Low agreement with another method is not an error.
- p-values are not corrected across every exploratory analysis in the
  appendix. The main inferential claims rely on pre-specified SSE/silhouette
  families and clearly labelled ablations.
