"""Generate LaTeX tables from the result CSVs.

Writes paper/tables/*.tex, which main.tex includes with \\input.  Keeping the
tables generated prevents numeric drift between the manuscript and results.
"""

from __future__ import annotations

from pathlib import Path

from _common import PAPER, RESULTS

import numpy as np
import pandas as pd

TABLES = PAPER / "tables"


def f3(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def write(name: str, content: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text(content.strip() + "\n", encoding="utf-8")


def main() -> None:
    main_summary = pd.read_csv(RESULTS / "main_summary.csv").set_index("method")
    main_df = pd.read_csv(RESULTS / "main_median.csv")
    seed_stab = pd.read_csv(RESULTS / "seed_stability.csv").set_index("method")
    subs = pd.read_csv(RESULTS / "subsample_stability.csv").set_index("method")
    runtime = pd.read_csv(RESULTS / "runtime.csv").set_index("method")
    linkage = pd.read_csv(RESULTS / "linkage.csv").set_index("linkage")
    profiles = pd.read_csv(RESULTS / "ward_cluster_profiles.csv")
    sched_summary = pd.read_csv(RESULTS / "schedule_ablation_summary.csv").set_index("arm")
    sched_tests = pd.read_csv(RESULTS / "schedule_ablation_tests.csv")
    stats = pd.read_csv(RESULTS / "stat_tests.csv")
    miss = pd.read_csv(RESULTS / "missing_sensitivity_summary.csv")
    epoch = pd.read_csv(RESULTS / "epoch_budget_summary.csv")
    ksens = pd.read_csv(RESULTS / "k_sensitivity_summary.csv")
    data_raw = pd.read_csv(RESULTS / ".." / "data" / "cereal.csv")
    features = [
        "calories",
        "protein",
        "fat",
        "sodium",
        "fiber",
        "carbo",
        "sugars",
        "potass",
        "vitamins",
    ]

    # ------------------------------------------------------------------ configs
    e_recipe = main_df[main_df.method == "emeans"].iloc[0]
    o_recipe = main_df[main_df.method == "omeans"].iloc[0]
    configs = rf"""
\begin{{table*}}[t]
\centering
\caption{{Compared configurations. All methods receive the same 77$\times$9 Min--Max-scaled matrix and $k=6$. Shared random initialization draws the same six rows for each seed. The fixed recipes shown are those actually resolved at $n=77$, $d=9$, $k=6$.}}
\label{{tab:configs}}
\footnotesize
\setlength{{\tabcolsep}}{{5pt}}
\begin{{tabular}}{{@{{}}p{{1.10in}}p{{1.00in}}p{{4.25in}}@{{}}}}
\toprule
Method & Initialization & Implementation and fixed recipe \\
\midrule
$k$-means (random) & shared random rows & scikit-learn 1.8.0 (Lloyd); $n_{{\mathrm{{init}}}}=1$, maxiter $=300$, tol $=10^{{-4}}$ \\
$k$-means++ & $k$-means++ seeding & scikit-learn 1.8.0 (Lloyd); $n_{{\mathrm{{init}}}}=1$, maxiter $=300$, tol $=10^{{-4}}$ \\
e-means & shared random rows & FAISS 1.16.1 \texttt{{NumpyEmeans}}; auto$\to$quality: $B={int(e_recipe['batch_size'])}$, $\alpha_0={e_recipe['alpha0']:.4f}$, 5 epochs ({int(e_recipe['n_iter'])} updates); cost-based revival \\
o-means$^\dagger$ & shared random rows & CPU port of o-means (commit 9ecbf0c); auto$\to$throughput: $B={int(o_recipe['batch_size'])}$, $\alpha_0={o_recipe['alpha0']:.4f}$, 5 epochs ({int(o_recipe['n_iter'])} updates); $\mathrm{{nlist}}=\mathrm{{nprobe}}=6$; mass revival $\tau=0.1$ \\
Ward & deterministic & scikit-learn 1.8.0; Euclidean agglomerative, $k=6$ \\
\bottomrule
\end{{tabular}}
\vspace{{2pt}}
\parbox{{\linewidth}}{{\footnotesize $^\dagger$ The reference o-means implementation requires CUDA and Triton. Our CPU port is documented in Appendix~\ref{{app:omeans}}; at $k=6$ every coarse cell is probed, so its assignment is exact dense assignment.}}
\end{{table*}}
"""
    write("tab_configs.tex", configs)

    # --------------------------------------------------------------------- main
    rows = []
    ward_sse = float(main_summary.loc["ward", "sse_mean"])
    names = {
        "kmeans_random": "$k$-means (random)",
        "kmeans_pp": "$k$-means++",
        "emeans": "e-means",
        "omeans": "o-means$^\\dagger$",
        "ward": "Ward",
    }
    order = ["kmeans_random", "kmeans_pp", "emeans", "omeans", "ward"]
    for m in order:
        r = main_summary.loc[m]
        beats = "-" if m == "ward" else f"{int((main_df.loc[main_df.method == m, 'sse'] < ward_sse).sum())}/100"
        rows.append(
            f"{names[m]} & {r['sse_mean']:.3f} ({r['sse_sd']:.3f}) & {r['sse_min']:.3f} & "
            f"{r['sil_mean']:.3f} ({r['sil_sd']:.3f}) & "
            f"{r['min_size_median']:.0f} [{r['min_size_min']:.0f}, {r['min_size_max']:.0f}] & {beats} \\\\"
        )
    main_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{Main quality results over 100 shared initializations. SSE is recomputed from final hard labels; lower is better. Silhouette is the mean Euclidean silhouette; higher is better. ``Best'' is the minimum SSE observed. Minimum cluster size is the median [range] over runs. ``Beats Ward'' counts runs with SSE below Ward's deterministic value. All 100 runs of every method returned six non-empty clusters. $^\dagger$CPU port of o-means; see Section~\ref{{sec:implementation}}.}}
\label{{tab:main}}
\footnotesize
\setlength{{\tabcolsep}}{{4.5pt}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
Method & SSE mean (SD) & SSE best & Silhouette mean (SD) & Min.\ cluster size & Runs beating Ward \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_main.tex", main_table)

    # ------------------------------------------------------------------ linkage
    rows = []
    for m in ["ward", "average", "complete", "single"]:
        r = linkage.loc[m]
        rows.append(
            f"{m.capitalize()} & {r['sse']:.3f} & {r['silhouette']:.3f} & {r['ari_vs_ward']:.3f} & {r['nmi_vs_ward']:.3f} \\\\"
        )
    link_table = rf"""
\begin{{table}}[t]
\centering
\caption{{Linkage sensitivity of agglomerative clustering on the primary data. ARI and NMI are measured against Ward's partition. All non-Ward linkages contain at least one singleton cluster; Ward's minimum cluster size is three.}}
\label{{tab:linkage}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Linkage & SSE & Silhouette & ARI vs.\ Ward & NMI vs.\ Ward \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    write("tab_linkage.tex", link_table)

    # ---------------------------------------------------------- stability/runtime
    rows = []
    for m in order:
        if m == "ward":
            seed_cell = "--"
        else:
            ss = seed_stab.loc[m]
            seed_cell = ci(ss["mean_pairwise_ari"], ss["ci_low"], ss["ci_high"])
        su = subs.loc[m]
        sub_cell = ci(su["mean_pairwise_ari"], su["pairwise_ci_low"], su["pairwise_ci_high"])
        full_cell = ci(su["mean_ari_to_full"], su["full_ci_low"], su["full_ci_high"])
        rt = runtime.loc[m]
        rt_cell = f"{rt['median_ms']:.2f} [{rt['q1_ms']:.2f}, {rt['q3_ms']:.2f}]"
        rows.append(f"{names[m]} & {seed_cell} & {sub_cell} & {full_cell} & {rt_cell} \\\\")
    stab_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{Stability and single-threaded runtime. Entries are means with 95\% bootstrap intervals. \emph{{Seed stability}}: mean pairwise ARI across all $\binom{{100}}{{2}}=4{{,}}950$ pairs of the 100 full-data runs (stochastic methods only; Ward is deterministic). \emph{{Subsample stability}}: mean pairwise ARI between 100 fits on random 62-cereal subsets, scored on shared in-bag rows. \emph{{Full-data agreement}}: mean ARI between each subset fit and the full-data seed-0 partition. Runtime is the median [IQR] of 120 warm fits in milliseconds; $^\dagger$CPU port, not the CUDA/Triton reference. See Appendix~\ref{{app:runtime}} for scope and caveats.}}
\label{{tab:stability_runtime}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Method & Seed stability & Subsample stability & Full-data agreement & Runtime (ms) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_stability_runtime.tex", stab_table)

    # -------------------------------------------------------------- ward profiles
    examples = {
        0: "Froot Loops; Cocoa Puffs; Lucky Charms",
        1: "Raisin Bran; Basic 4; Mueslix Crispy Blend",
        2: "Corn Flakes; Cheerios; Special K",
        3: "Puffed Rice; Shredded Wheat; Maypo",
        4: "Product 19; Total Whole Grain; Total Corn Flakes",
        5: "All-Bran; 100\\% Bran; All-Bran with Extra Fiber",
    }
    rows = []
    for _, r in profiles.iterrows():
        c = int(r["cluster"])
        # Make sure the hand-chosen examples really belong to this Ward cluster.
        for ex in examples[c].replace("\\%", "%").split("; "):
            assert ex in r["cereals"].split("; "), (c, ex)
        rows.append(
            f"{c} & {int(r['n'])} & {r['calories_mean']:.0f} & {r['fiber_mean']:.1f} & "
            f"{r['sugars_mean']:.1f} & {r['sodium_mean']:.0f} & {r['potass_mean']:.0f} & "
            f"{r['vitamins_mean']:.0f} & {examples[c]} \\\\"
        )
    prof_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{Cluster composition for the primary Ward partition, ordered by decreasing size. Values are raw-label cluster means in the units of the 80 Cereals data (per stated serving): calories; fibre and sugars in g; sodium and potassium in mg; vitamins as \% FDA. The partition separates sweet low-fibre cereals (C0), bran/raisin/oat cereals (C1), whole-grain flakes (C2), low-sodium cooked/wheat cereals (C3), vitamin-fortified cereals (C4), and high-fibre bran (C5).}}
\label{{tab:profiles}}
\footnotesize
\setlength{{\tabcolsep}}{{3.7pt}}
\begin{{tabular}}{{@{{}}cccccccc l@{{}}}}
\toprule
 & & \multicolumn{{3}}{{c}}{{Mean per serving}} & \multicolumn{{3}}{{c}}{{Mean per serving}} & \\
\cmidrule(lr){{3-5}}\cmidrule(lr){{6-8}}
Cluster & $n$ & Cal. & Fibre & Sugars & Sodium & Potass. & Vit. & Example cereals \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_profiles.tex", prof_table)

    # ------------------------------------------------------------- missing table
    rows = []
    for scenario, label in [("median", "Median (primary)"), ("mean", "Mean"), ("complete", "Complete case")]:
        sub = miss[miss.impute == scenario].set_index("method")
        n = int(sub["n"].iloc[0])
        vals = " & ".join(f"{sub.loc[m, 'sse_mean']:.3f} ({sub.loc[m, 'sse_sd']:.3f})" for m in order)
        rows.append(f"{label} & {n} & {vals} \\\\")
    miss_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{Missing-value sensitivity: mean SSE (SD) over 50 shared seeds under three pre-specified treatments of the $-1$ sentinel values and a consistent within-scenario Min--Max scaling. Values are not comparable across rows because the data/scaling changes; compare methods within a row. Ward has the lowest mean SSE and e-means the second-lowest in every scenario. $^\dagger$CPU port of o-means.}}
\label{{tab:missing}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
Treatment & $n$ & $k$-means (random) & $k$-means++ & e-means & o-means$^\dagger$ & Ward \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_missing.tex", miss_table)

    # ----------------------------------------------------------- schedule tables
    arm_labels = {
        "e_quality": "e-means, quality",
        "e_throughput": "e-means, throughput",
        "o_quality": "o-means$^\\dagger$, quality",
        "o_throughput": "o-means$^\\dagger$, throughput",
    }
    rows = []
    for arm in ["e_quality", "e_throughput", "o_quality", "o_throughput"]:
        r = sched_summary.loc[arm]
        rows.append(
            f"{arm_labels[arm]} & {int(r['batch_size'])} & {r['alpha0']:.4f} & {int(r['total_steps'])} & "
            f"{r['splits_mean']:.2f} & {r['sse_mean']:.3f} ({r['sse_sd']:.3f}) & {r['sil_mean']:.3f} ({r['sil_sd']:.3f}) \\\\"
        )
    sched_arms_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{Two-by-two batch-law ablation over 100 shared seeds. Both implementations use the same initial centres per seed; at $k=6$ the o-means port uses exact dense assignment.}}
\label{{tab:schedule_arms}}
\footnotesize
\setlength{{\tabcolsep}}{{2.8pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
Arm & $B$ & $\alpha_0$ & Upd. & Splits & SSE mean (SD) & Silh.\ mean (SD) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_schedule_arms.tex", sched_arms_table)

    rows = []
    for _, r in sched_tests.iterrows():
        lo, hi = r["diff_ci_low"], r["diff_ci_high"]
        p = "$<$0.0001" if r["p_raw"] < 1e-4 else f"{r['p_raw']:.4f}"
        ph = "$<$0.0001" if r["p_holm"] < 1e-4 else f"{r['p_holm']:.4f}"
        rows.append(
            f"{r['contrast']} & {r['mean_diff_a_minus_b']:+.3f} [{lo:+.3f}, {hi:+.3f}] & {p} & {ph} & {r['effect_size']:+.3f} \\\\"
        )
    sched_tests_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{Planned paired contrasts for the batch-law ablation (two-sided Wilcoxon signed-rank, Holm-adjusted across the four comparisons). Positive differences mean arm A has higher SSE.}}
\label{{tab:schedule_tests}}
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Contrast (A vs.\ B) & $\Delta$ SSE [95\% CI] & $p_{{\mathrm{{raw}}}}$ & $p_{{\mathrm{{Holm}}}}$ & $r$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_schedule_tests.tex", sched_tests_table)

    # --------------------------------------------------------------- epoch table
    rows = []
    for _, r in epoch.iterrows():
        name = "e-means" if r["method"] == "emeans" else "o-means$^\\dagger$"
        rows.append(
            f"{name} & {int(r['nepochs'])} & {int(r['batch_size'])} & {int(r['total_steps'])} & "
            f"{r['sse_mean']:.3f} ({r['sse_sd']:.3f}) & {r['sil_mean']:.3f} ({r['sil_sd']:.3f}) \\\\"
        )
    epoch_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{Epoch-budget sensitivity (30 shared seeds). Each budget re-resolves the reference batch and step laws; higher budgets also change the batch size. For reference, Ward's SSE is 12.705 and silhouette is 0.313.}}
\label{{tab:epoch}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
Method & Epochs $T$ & $B$ & Updates & SSE mean (SD) & Silh.\ mean (SD) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_epoch.tex", epoch_table)

    # ----------------------------------------------------------------- k table
    pivot = ksens.pivot(index="k", columns="method", values="sse_mean").loc[[3, 4, 5, 6, 8, 10]]
    rows = []
    for k, r in pivot.iterrows():
        rows.append(
            f"{k} & {r['kmeans_random']:.3f} & {r['kmeans_pp']:.3f} & {r['emeans']:.3f} & {r['omeans']:.3f} & {r['ward']:.3f} \\\\"
        )
    k_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{Exploratory $k$-sensitivity: mean SSE over 30 shared seeds (lower is better). The pre-specified benchmark uses $k=6$. At $k=3,4$ e-means has lower mean SSE than Ward; from $k=5$ onward Ward has the lowest mean SSE.}}
\label{{tab:ksens}}
\footnotesize
\setlength{{\tabcolsep}}{{3.8pt}}
\begin{{tabular}}{{@{{}}lccccc@{{}}}}
\toprule
$k$ & $k$-means (random) & $k$-means++ & e-means & o-means$^\dagger$ & Ward \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_ksens.tex", k_table)

    # ---------------------------------------------------------------- stats tables
    for metric, fname in [("sse", "tab_stats_sse.tex"), ("silhouette", "tab_stats_sil.tex")]:
        sub = stats[stats.metric == metric]
        pretty = {
            "kmeans_random": "$k$-means (random)",
            "kmeans_pp": "$k$-means++",
            "emeans": "e-means",
            "omeans": "o-means$^\\dagger$",
            "ward": "Ward",
        }
        rows = []
        for _, r in sub.iterrows():
            p = "$<$0.0001" if r["p_raw"] < 1e-4 else f"{r['p_raw']:.4f}"
            ph = "$<$0.0001" if r["p_holm"] < 1e-4 else f"{r['p_holm']:.4f}"
            lo, hi = r["diff_ci_low"], r["diff_ci_high"]
            test_label = {
                "paired Wilcoxon signed-rank": "paired Wilcoxon",
                "Mann-Whitney U (two-sided)": "Mann--Whitney $U$",
                "one-sample Wilcoxon signed-rank vs fixed Ward": "one-sample Wilcoxon vs Ward",
            }[r["test"]]
            a, b = r["pair"].split(" vs ")
            pair_label = f"{pretty[a]} vs.\\ {pretty[b]}"
            rows.append(
                f"{pair_label} & {test_label} & {r['mean_diff_a_minus_b']:+.3f} [{lo:+.3f}, {hi:+.3f}] & {p} & {ph} & {r['effect_size']:+.2f} \\\\"
            )
        label = "SSE" if metric == "sse" else "silhouette"
        cap = (
            "Pairwise tests for within-cluster SSE. Positive differences mean the first method has higher SSE (worse). "
            if metric == "sse"
            else "Pairwise tests for mean silhouette. Positive differences mean the first method has higher silhouette (better). "
        )
        cap += "Intervals are 95\\% bootstrap intervals for the mean difference (paired resampling for paired/common-init tests, unpaired bootstrap otherwise). $p_{\\mathrm{raw}}$ is two-sided; $p_{\\mathrm{Holm}}$ adjusts the ten tests within this metric. $r$ is the matched-pairs or rank-biserial effect size (positive means the first method tends to be larger)."
        out = rf"""
\begin{{table*}}[t]
\centering
\caption{{{cap}}}
\label{{tab:stats_{metric}}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}llcccc@{{}}}}
\toprule
Pair (A vs.\ B) & Test & $\Delta$ {label} [95\% CI] & $p_{{\mathrm{{raw}}}}$ & $p_{{\mathrm{{Holm}}}}$ & $r$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
        write(fname, out)

    # ---------------------------------------------------------------- data table
    rows = []
    for feature in features:
        col = data_raw[feature]
        missing = int((col == -1).sum())
        valid = col[col != -1]
        median = float(valid.median())
        rows.append(
            f"\\texttt{{{feature}}} & {missing} & {valid.min():g} & {median:g} & {valid.max():g} \\\\"
        )
    data_table = rf"""
\begin{{table*}}[t]
\centering
\caption{{The nine nutritional features in the 80 Cereals data ($n=77$). Values of $-1$ are missing-value sentinels and are excluded from these summaries; the primary analysis imputes the feature median.}}
\label{{tab:data}}
\footnotesize
\setlength{{\tabcolsep}}{{4pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Feature & Missing & Min & Median & Max \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write("tab_data.tex", data_table)

    print("Wrote LaTeX tables to paper/tables/")


if __name__ == "__main__":
    main()
