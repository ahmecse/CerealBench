"""Statistical analysis and derived result tables for CerealBench.

Reads the raw experiment CSVs, performs the pre-specified descriptive and
inferential analyses, and writes machine-readable summaries under results/.
Every number quoted in the paper is generated here or by make_figures.py /
make_tables.py from the same raw files.
"""

from __future__ import annotations

import math
from itertools import combinations

from _common import RESULTS, read_json, write_json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, wilcoxon
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from cerealbench.data import FEATURES, prepare_data
from cerealbench.metrics import cluster_sizes, recompute_sse
from cerealbench.methods import DISPLAY_NAMES, K, MAIN_METHODS

ORDER = list(MAIN_METHODS)
BOOT_REPS = 10_000
RNG_SEED = 20261216
METHOD_LABEL = {
    "kmeans_random": "k-means (random)",
    "kmeans_pp": "k-means++",
    "emeans": "e-means",
    "omeans": "o-means",
    "ward": "Ward",
    "average": "Average",
    "complete": "Complete",
    "single": "Single",
}


# --------------------------------------------------------------------- helpers
def bootstrap_mean(x: np.ndarray, reps: int = BOOT_REPS, seed: int = RNG_SEED) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(reps, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def bootstrap_paired_diff(a: np.ndarray, b: np.ndarray, reps: int = BOOT_REPS, seed: int = RNG_SEED) -> tuple[float, float]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return bootstrap_mean(d, reps=reps, seed=seed)


def matched_pairs_rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Rank-biserial correlation for paired differences a-b (zeros discarded)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    r_plus = ranks[d > 0].sum()
    r_minus = ranks[d < 0].sum()
    return float((r_plus - r_minus) / (r_plus + r_minus))


def mannwhitney_rank_biserial(first: np.ndarray, second: np.ndarray) -> float:
    u, _ = mannwhitneyu(first, second, alternative="two-sided")
    return float(2.0 * u / (len(first) * len(second)) - 1.0)


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * float(p_values[idx]))
        running = max(running, value)
        adjusted[idx] = running
    return adjusted.tolist()


def bootstrap_ari_stability(matrix: np.ndarray, reps: int = 2000, seed: int = 31) -> tuple[float, float]:
    """Bootstrap mean off-diagonal ARI by resampling runs with replacement."""
    rng = np.random.default_rng(seed)
    n = matrix.shape[0]
    vals = np.empty(reps)
    for i in range(reps):
        take = rng.integers(0, n, size=n)
        sub = matrix[np.ix_(take, take)]
        vals[i] = (sub.sum() - np.trace(sub)) / (n * (n - 1))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def pairwise_tests(frame: pd.DataFrame, metric: str) -> list[dict]:
    """All 10 pairs among the five main methods, with appropriate tests."""
    pivot = frame.pivot(index="seed", columns="method", values=metric)
    common_init = {"kmeans_random", "emeans", "omeans"}
    rows = []
    for a, b in combinations(ORDER, 2):
        x = pivot[a].to_numpy()
        y = pivot[b].to_numpy()
        mean_a, mean_b = float(x.mean()), float(y.mean())
        if a in common_init and b in common_init:
            test = "paired Wilcoxon signed-rank"
            stat, p = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
            effect = matched_pairs_rank_biserial(x, y)
            effect_name = "matched-pairs rank-biserial"
            lo, hi = bootstrap_paired_diff(x, y)
        elif a == "kmeans_pp" or b == "kmeans_pp":
            test = "Mann-Whitney U (two-sided)"
            stat, p = mannwhitneyu(x, y, alternative="two-sided")
            effect = mannwhitney_rank_biserial(x, y)
            effect_name = "rank-biserial"
            lo, hi = bootstrap_paired_diff(x, y, seed=RNG_SEED + 1)  # descriptive bootstrap of independent diff
        elif a == "ward" or b == "ward":
            test = "one-sample Wilcoxon signed-rank vs fixed Ward"
            d = x - y
            stat, p = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
            effect = matched_pairs_rank_biserial(x, y)
            effect_name = "matched-pairs rank-biserial"
            lo, hi = bootstrap_paired_diff(x, y)
        else:
            raise AssertionError("unhandled pair")
        rows.append(
            {
                "metric": metric,
                "pair": f"{a} vs {b}",
                "method_a": a,
                "method_b": b,
                "test": test,
                "mean_a": mean_a,
                "mean_b": mean_b,
                "mean_diff_a_minus_b": mean_a - mean_b,
                "diff_ci_low": lo,
                "diff_ci_high": hi,
                "statistic": float(stat),
                "p_raw": float(p),
                "effect_size": float(effect),
                "effect_name": effect_name,
                "n_a": len(x),
                "n_b": len(y),
                "paired_by_seed": a in common_init and b in common_init,
            }
        )
    adjusted = holm_adjust([r["p_raw"] for r in rows])
    for r, padj in zip(rows, adjusted):
        r["p_holm"] = padj
    return rows


# ----------------------------------------------------------------------- main
def main() -> None:
    main_df = pd.read_csv(RESULTS / "main_median.csv")
    main_df["method"] = pd.Categorical(main_df["method"], categories=ORDER, ordered=True)

    # ---- main summary with bootstrap mean CIs
    summary_rows = []
    for method in ORDER:
        sub = main_df[main_df.method == method]
        sse = sub["sse"].to_numpy()
        sil = sub["silhouette"].to_numpy()
        sse_lo, sse_hi = bootstrap_mean(sse)
        sil_lo, sil_hi = bootstrap_mean(sil)
        sizes = sub["min_cluster_size"].to_numpy()
        summary_rows.append(
            {
                "method": method,
                "display": METHOD_LABEL[method],
                "n_runs": len(sub),
                "sse_mean": float(sse.mean()),
                "sse_sd": float(sse.std(ddof=1)),
                "sse_median": float(np.median(sse)),
                "sse_q1": float(np.quantile(sse, 0.25)),
                "sse_q3": float(np.quantile(sse, 0.75)),
                "sse_min": float(sse.min()),
                "sse_max": float(sse.max()),
                "sse_mean_ci_low": sse_lo,
                "sse_mean_ci_high": sse_hi,
                "sil_mean": float(sil.mean()),
                "sil_sd": float(sil.std(ddof=1)),
                "sil_median": float(np.median(sil)),
                "sil_min": float(sil.min()),
                "sil_max": float(sil.max()),
                "sil_mean_ci_low": sil_lo,
                "sil_mean_ci_high": sil_hi,
                "min_size_median": float(np.median(sizes)),
                "min_size_min": int(sizes.min()),
                "min_size_max": int(sizes.max()),
                "nonempty_all_k": bool((sub["n_nonempty"] == K).all()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "main_summary.csv", index=False)

    # ---- planned statistical tests: SSE and silhouette
    tests = pairwise_tests(main_df, "sse") + pairwise_tests(main_df, "silhouette")
    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(RESULTS / "stat_tests.csv", index=False)

    # ---- seed stability (mean pairwise ARI across the 100 runs)
    seed_labels = np.load(RESULTS / "main_labels_median.npz")
    n_runs = 100
    seed_rows = []
    for method in ORDER:
        if method == "ward":
            seed_rows.append(
                {
                    "method": method,
                    "mean_pairwise_ari": np.nan,
                    "sd_pairwise_ari": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "n_pairs": 0,
                    "note": "deterministic",
                }
            )
            continue
        ys = [seed_labels[f"{method}__seed{s}"] for s in range(n_runs)]
        ari_mat = np.eye(n_runs)
        for a in range(n_runs):
            for b in range(a + 1, n_runs):
                ari_mat[a, b] = ari_mat[b, a] = adjusted_rand_score(ys[a], ys[b])
        iu = np.triu_indices(n_runs, k=1)
        lo, hi = bootstrap_ari_stability(ari_mat)
        seed_rows.append(
            {
                "method": method,
                "mean_pairwise_ari": float(ari_mat[iu].mean()),
                "sd_pairwise_ari": float(ari_mat[iu].std(ddof=1)),
                "ci_low": lo,
                "ci_high": hi,
                "n_pairs": len(iu[0]),
                "note": "",
            }
        )
    seed_stab = pd.DataFrame(seed_rows)
    seed_stab.to_csv(RESULTS / "seed_stability.csv", index=False)

    # ---- representative partitions: seed whose SSE is closest to method median
    sse_pivot = main_df.pivot(index="seed", columns="method", values="sse")
    rep_seeds = {}
    for method in ORDER:
        vals = sse_pivot[method]
        median = vals.median()
        rep_seeds[method] = int((vals - median).abs().idxmin())
    agreement_rows = []
    for i, a in enumerate(ORDER):
        for b in ORDER[:i]:
            ya = seed_labels[f"{a}__seed{rep_seeds[a]}"]
            yb = seed_labels[f"{b}__seed{rep_seeds[b]}"]
            agreement_rows.append(
                {
                    "method_a": a,
                    "method_b": b,
                    "ari": float(adjusted_rand_score(ya, yb)),
                    "nmi": float(normalized_mutual_info_score(ya, yb, average_method="arithmetic")),
                }
            )
    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(RESULTS / "representative_agreement.csv", index=False)

    # ---- expected best-of-N and probability of beating Ward
    ward_sse = float(sse_pivot["ward"].iloc[0])
    best_rows = []
    for method in ORDER[:-1]:
        x = np.sort(sse_pivot[method].to_numpy())
        n = len(x)
        n_lt = int((x < ward_sse).sum())
        for n_runs in range(1, 31):
            denom = math.comb(n, n_runs)
            expected = sum(
                x[i] * math.comb(n - i - 1, n_runs - 1) / denom
                for i in range(0, n - n_runs + 1)
            )
            p_beat = 1.0 - math.comb(n - n_lt, n_runs) / denom if n - n_lt >= n_runs else 1.0
            best_rows.append(
                {
                    "method": method,
                    "n_runs": n_runs,
                    "expected_best_sse": float(expected),
                    "prob_beats_ward": float(p_beat),
                    "n_runs_below_ward_in_100": n_lt,
                }
            )
    best_of_n = pd.DataFrame(best_rows)
    best_of_n.to_csv(RESULTS / "best_of_n.csv", index=False)

    # ---- linkage sensitivity
    linkage = pd.read_csv(RESULTS / "linkage.csv")
    linkage.to_csv(RESULTS / "linkage_annotated.csv", index=False)

    # ---- schedule ablation: 2x2 paired tests
    sched = pd.read_csv(RESULTS / "schedule_ablation.csv")
    sched_pivot = sched.pivot(index="seed", columns="arm", values="sse")
    contrasts = [
        ("e_quality", "e_throughput", "e-means: quality vs throughput"),
        ("o_quality", "o_throughput", "o-means: quality vs throughput"),
        ("e_quality", "o_quality", "quality batch: e-means vs o-means"),
        ("e_throughput", "o_throughput", "throughput batch: e-means vs o-means"),
    ]
    sched_tests = []
    for a, b, label in contrasts:
        x, y = sched_pivot[a].to_numpy(), sched_pivot[b].to_numpy()
        stat, p = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
        lo, hi = bootstrap_paired_diff(x, y)
        sched_tests.append(
            {
                "contrast": label,
                "arm_a": a,
                "arm_b": b,
                "mean_a": float(x.mean()),
                "mean_b": float(y.mean()),
                "mean_diff_a_minus_b": float((x - y).mean()),
                "diff_ci_low": lo,
                "diff_ci_high": hi,
                "statistic": float(stat),
                "p_raw": float(p),
                "effect_size": matched_pairs_rank_biserial(x, y),
                "effect_name": "matched-pairs rank-biserial",
            }
        )
    padj = holm_adjust([r["p_raw"] for r in sched_tests])
    for r, p in zip(sched_tests, padj):
        r["p_holm"] = p
    sched_tests_df = pd.DataFrame(sched_tests)
    sched_tests_df.to_csv(RESULTS / "schedule_ablation_tests.csv", index=False)
    sched_summary = (
        sched.groupby("arm", sort=False)
        .agg(
            sse_mean=("sse", "mean"),
            sse_sd=("sse", "std"),
            sse_median=("sse", "median"),
            sil_mean=("silhouette", "mean"),
            sil_sd=("silhouette", "std"),
            batch_size=("batch_size", "first"),
            alpha0=("alpha0", "first"),
            total_steps=("total_steps", "first"),
            splits_mean=("n_splits", "mean"),
        )
        .reset_index()
    )
    for i, row in sched_summary.iterrows():
        arm = row["arm"]
        lo, hi = bootstrap_mean(sched.loc[sched.arm == arm, "sse"].to_numpy())
        sched_summary.loc[i, "sse_ci_low"] = lo
        sched_summary.loc[i, "sse_ci_high"] = hi
    sched_summary.to_csv(RESULTS / "schedule_ablation_summary.csv", index=False)

    # ---- missing-value sensitivity
    miss = pd.read_csv(RESULTS / "missing_sensitivity_runs.csv")
    miss_summary = (
        miss.groupby(["impute", "method"])
        .agg(
            n=("n", "first"),
            sse_mean=("sse", "mean"),
            sse_sd=("sse", "std"),
            sil_mean=("silhouette", "mean"),
            sil_sd=("silhouette", "std"),
        )
        .reset_index()
    )
    # rank within each imputation scenario
    miss_summary["sse_rank"] = miss_summary.groupby("impute")["sse_mean"].rank(method="min").astype(int)
    miss_summary.to_csv(RESULTS / "missing_sensitivity_summary.csv", index=False)

    # ---- epoch budget
    epoch = pd.read_csv(RESULTS / "epoch_budget.csv")
    epoch_summary = (
        epoch.groupby(["method", "nepochs", "batch_size", "total_steps"], sort=False)
        .agg(sse_mean=("sse", "mean"), sse_sd=("sse", "std"), sil_mean=("silhouette", "mean"), sil_sd=("silhouette", "std"))
        .reset_index()
    )
    epoch_summary.to_csv(RESULTS / "epoch_budget_summary.csv", index=False)

    # ---- k sensitivity
    ksens = pd.read_csv(RESULTS / "k_sensitivity.csv")
    k_summary = (
        ksens.groupby(["k", "method"], sort=False)
        .agg(sse_mean=("sse", "mean"), sse_sd=("sse", "std"), sil_mean=("silhouette", "mean"), sil_sd=("silhouette", "std"))
        .reset_index()
    )
    k_summary["sse_rank"] = k_summary.groupby("k")["sse_mean"].rank(method="min").astype(int)
    k_summary.to_csv(RESULTS / "k_sensitivity_summary.csv", index=False)

    # ---- runtime summary: join wall and CPU
    runtime = pd.read_csv(RESULTS / "runtime.csv")
    runtime.to_csv(RESULTS / "runtime_annotated.csv", index=False)

    # ---- Ward cluster profiles (raw nutrient means), for interpretation
    data = prepare_data("median")
    ward_labels = np.load(RESULTS / "linkage_labels.npz")["ward"]
    ward_labels = ward_labels.astype(int)
    raw = data.frame
    profile_rows = []
    for cluster in range(K):
        mask = ward_labels == cluster
        sub = raw.loc[mask]
        row = {"cluster": cluster, "n": int(mask.sum())}
        for feature in FEATURES:
            row[f"{feature}_mean"] = float(sub[feature].mean())
        row["cereals"] = "; ".join(sub["name"].tolist())
        row["manufacturers"] = ", ".join(
            f"{k}:{int(v)}" for k, v in sub["mfr"].value_counts().sort_index().items()
        )
        row["types"] = ", ".join(f"{k}:{int(v)}" for k, v in sub["type"].value_counts().sort_index().items())
        profile_rows.append(row)
    profiles = pd.DataFrame(profile_rows)
    profiles.to_csv(RESULTS / "ward_cluster_profiles.csv", index=False)

    # ---- compact key numbers for the manuscript
    key = {
        "n": int(len(data.X)),
        "d": int(data.X.shape[1]),
        "k": K,
        "ward_sse": ward_sse,
        "representative_seeds": rep_seeds,
        "n_missing_cells": data.n_missing_cells,
        "n_complete_rows": data.n_complete_case_rows,
        "missing_by_feature": data.missing_by_feature,
        "rep_seeds": rep_seeds,
        "seed_stability": {r["method"]: r["mean_pairwise_ari"] for r in seed_rows},
        "best_of_n_5": best_of_n[best_of_n.n_runs == 5].set_index("method").to_dict("index"),
        "best_of_n_20": best_of_n[best_of_n.n_runs == 20].set_index("method").to_dict("index"),
    }
    write_json(RESULTS / "key_numbers.json", key)

    # ---- human-readable report
    lines = ["=== MAIN SUMMARY ===", summary.round(4).to_string(index=False), "", "=== STAT TESTS ==="]
    for metric in ("sse", "silhouette"):
        lines.append(f"-- {metric} --")
        lines.append(
            tests_df[tests_df.metric == metric][
                ["pair", "test", "mean_diff_a_minus_b", "p_raw", "p_holm", "effect_size"]
            ].round(5).to_string(index=False)
        )
    lines += ["", "=== SEED STABILITY ===", seed_stab.round(4).to_string(index=False)]
    lines += ["", "=== REPRESENTATIVE AGREEMENT ===", agreement.round(4).to_string(index=False)]
    lines += ["", "=== SCHEDULE ABLATION ===", sched_summary.round(4).to_string(index=False), "", sched_tests_df.round(5).to_string(index=False)]
    lines += ["", "=== MISSING SENSITIVITY ===", miss_summary.round(4).to_string(index=False)]
    lines += ["", "=== EPOCH BUDGET ===", epoch_summary.round(4).to_string(index=False)]
    lines += ["", "=== K SENSITIVITY ===", k_summary.round(4).to_string(index=False)]
    lines += ["", "=== BEST OF N (selected) ===", best_of_n[best_of_n.n_runs.isin([1, 3, 5, 10, 20])].round(4).to_string(index=False)]
    (RESULTS / "analysis_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
