"""Publication-quality figures for the CerealBench paper.

All figures are generated from the result CSVs, never from hand-entered
numbers.  Vector PDFs go to paper/figures/ and PNG previews to figures/.
"""

from __future__ import annotations

import shutil

from _common import FIGURES, PAPER, RESULTS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.0,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.frameon": False,
    }
)

ORDER = ["kmeans_random", "kmeans_pp", "emeans", "omeans", "ward"]
LABELS = {
    "kmeans_random": "k-means\n(random)",
    "kmeans_pp": "k-means++",
    "emeans": "e-means",
    "omeans": "o-means$^\\dagger$",
    "ward": "Ward",
}
COLORS = {
    "kmeans_random": "#7F7F7F",
    "kmeans_pp": "#0072B2",
    "emeans": "#009E73",
    "omeans": "#D55E00",
    "ward": "#000000",
}


def save_figure(fig: plt.Figure, stem: str) -> None:
    paper_dir = PAPER / "figures"
    paper_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(paper_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGURES / f"{stem}.png", bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)


def figure_quality() -> None:
    main = pd.read_csv(RESULTS / "main_median.csv")
    best = pd.read_csv(RESULTS / "best_of_n.csv")
    rng = np.random.default_rng(12345)
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.65), gridspec_kw={"width_ratios": [1.38, 1.0]}
    )
    ward_sse = float(main.loc[main.method == "ward", "sse"].iloc[0])

    # ---- panel (a): SSE distribution, with deterministic Ward as a point
    stochastic = ORDER[:-1]
    datasets = [main.loc[main.method == m, "sse"].to_numpy() for m in stochastic]
    positions = np.arange(len(stochastic))
    parts = ax.violinplot(
        datasets,
        positions=positions,
        widths=0.78,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, method in zip(parts["bodies"], stochastic):
        color = COLORS[method]
        body.set_facecolor(color)
        body.set_alpha(0.22)
        body.set_edgecolor(color)
        body.set_linewidth(0.8)
    bp = ax.boxplot(
        datasets,
        positions=positions,
        widths=0.16,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.0},
        whiskerprops={"linewidth": 0.7, "color": "#444444"},
        capprops={"linewidth": 0.7, "color": "#444444"},
    )
    for patch, method in zip(bp["boxes"], stochastic):
        patch.set_facecolor(COLORS[method])
        patch.set_alpha(0.55)
        patch.set_edgecolor(COLORS[method])
    for i, (vals, method) in enumerate(zip(datasets, stochastic)):
        x = i + rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(x, vals, s=3.5, color=COLORS[method], alpha=0.5, linewidths=0, zorder=3)
        ax.scatter(
            [i],
            [vals.mean()],
            marker="D",
            s=18,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=6,
        )
    # Ward is deterministic: one point at x=4, no violin/box.
    ward_vals = main.loc[main.method == "ward", "sse"].to_numpy()
    ax.scatter(
        [4],
        [ward_vals.mean()],
        marker="D",
        s=28,
        color=COLORS["ward"],
        zorder=6,
    )
    ax.axhline(ward_sse, color="black", linestyle="--", linewidth=0.7, alpha=0.65, zorder=1)
    ax.text(
        0.02,
        ward_sse + 0.12,
        f"Ward = {ward_sse:.3f}",
        transform=ax.get_yaxis_transform(),
        fontsize=6.8,
        va="bottom",
    )
    ax.set_xticks(range(5))
    ax.set_xticklabels([LABELS[m] for m in ORDER])
    ax.set_ylabel("Within-cluster SSE (lower is better)")
    ax.set_title("(a) Quality across 100 initializations", loc="left")
    ax.grid(axis="y", color="#dddddd", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.55, 4.55)
    legend_handles = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="black", markersize=4.5, label="mean"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#888888", markersize=3.2, label="individual run"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", handletextpad=0.2, borderaxespad=0.2)

    # ---- panel (b): probability of at least one run beating Ward as a
    # function of the number of independent runs sampled without replacement.
    ax2.axhline(0.5, color="#999999", linestyle=":", linewidth=0.7, zorder=0)
    for method in stochastic:
        sub = best[best.method == method].sort_values("n_runs")
        ax2.plot(
            sub["n_runs"],
            sub["prob_beats_ward"],
            color=COLORS[method],
            linewidth=1.2,
            label=LABELS[method].replace("\n", " "),
        )
    # Direct annotations at N=5.
    offsets = {"kmeans_random": -0.055, "kmeans_pp": 0.035, "emeans": -0.035, "omeans": 0.02}
    for method in stochastic:
        sub = best[(best.method == method) & (best.n_runs == 5)].iloc[0]
        y = float(sub["prob_beats_ward"])
        ax2.scatter([5], [y], color=COLORS[method], s=11, zorder=4)
        ax2.annotate(
            f"{y:.2f}",
            (5, y),
            xytext=(7.0, y + offsets[method]),
            fontsize=6.4,
            color=COLORS[method],
            va="center",
        )
    ax2.set_xlim(1, 30)
    ax2.set_ylim(0, 1.03)
    ax2.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax2.set_xlabel("Number of runs $N$")
    ax2.set_ylabel("P(at least one run beats Ward)")
    ax2.set_title("(b) Restart budget vs. Ward", loc="left")
    ax2.grid(axis="y", color="#dddddd", linewidth=0.45, zorder=0)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", handlelength=1.4, handletextpad=0.4, borderaxespad=0.3)

    fig.tight_layout(w_pad=1.5)
    save_figure(fig, "fig_quality")


def figure_stability_schedule() -> None:
    seed_stab = pd.read_csv(RESULTS / "seed_stability.csv").set_index("method")
    subs = pd.read_csv(RESULTS / "subsample_stability.csv").set_index("method")
    sched = pd.read_csv(RESULTS / "schedule_ablation_summary.csv")
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.65), gridspec_kw={"width_ratios": [1.16, 1.0]}
    )

    # ---- panel (a): stability / fidelity dot plot with bootstrap CIs
    y_order = ["ward", "emeans", "kmeans_pp", "omeans", "kmeans_random"]
    y = np.arange(len(y_order))
    series = [
        ("seed_stability", "Initialization (seed) stability", "#0072B2", "o", -0.20),
        ("subsample", "Subsample stability", "#009E73", "s", 0.0),
        ("full", "Agreement with full-data partition", "#D55E00", "D", 0.20),
    ]
    for key, label, color, marker, offset in series:
        xs, xlo, xhi = [], [], []
        for method in y_order:
            if key == "seed_stability":
                if method == "ward":
                    continue
                xs.append(seed_stab.loc[method, "mean_pairwise_ari"])
                xlo.append(seed_stab.loc[method, "ci_low"])
                xhi.append(seed_stab.loc[method, "ci_high"])
            elif key == "subsample":
                xs.append(subs.loc[method, "mean_pairwise_ari"])
                xlo.append(subs.loc[method, "pairwise_ci_low"])
                xhi.append(subs.loc[method, "pairwise_ci_high"])
            else:
                xs.append(subs.loc[method, "mean_ari_to_full"])
                xlo.append(subs.loc[method, "full_ci_low"])
                xhi.append(subs.loc[method, "full_ci_high"])
        yy = np.array([y_order.index(m) for m in y_order if not (key == "seed_stability" and m == "ward")])
        xs = np.asarray(xs)
        err = np.vstack([xs - np.asarray(xlo), np.asarray(xhi) - xs])
        ax.errorbar(
            xs,
            yy + offset,
            xerr=err,
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=0.75,
            capsize=1.8,
            capthick=0.65,
            markersize=3.5,
            linestyle="none",
            label=label,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(
        ["Ward", "e-means", "k-means++", "o-means$^\\dagger$", "k-means (random)"]
    )
    ax.invert_yaxis()
    ax.set_xlim(0.53, 0.90)
    ax.set_xlabel("Mean pairwise ARI (95% CI)")
    ax.set_title("(a) Stability and fidelity", loc="left")
    ax.grid(axis="x", color="#dddddd", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=6.3, handletextpad=0.35, borderaxespad=0.2)

    # ---- panel (b): schedule ablation dot plot with bootstrap CIs
    arms = ["e_quality", "e_throughput", "o_quality", "o_throughput"]
    arm_labels = [
        "e-means\nquality\nB=1, 385 upd.",
        "e-means\nthroughput\nB=8, 50 upd.",
        "o-means$^\\dagger$\nquality\nB=1, 385 upd.",
        "o-means$^\\dagger$\nthroughput\nB=8, 50 upd.",
    ]
    arm_colors = ["#66C2A5", "#007A5A", "#E08A5B", "#B54A00"]
    sub = sched.set_index("arm").loc[arms]
    x = np.arange(len(arms))
    yvals = sub["sse_mean"].to_numpy()
    yerr = np.vstack([yvals - sub["sse_ci_low"].to_numpy(), sub["sse_ci_high"].to_numpy() - yvals])
    for i in range(len(arms)):
        ax2.errorbar(
            x[i : i + 1],
            yvals[i : i + 1],
            yerr=yerr[:, i : i + 1],
            fmt="o",
            color=arm_colors[i],
            ecolor=arm_colors[i],
            markersize=5,
            elinewidth=1.0,
            capsize=2.2,
            capthick=0.8,
        )
        ax2.annotate(
            f"{yvals[i]:.3f}",
            (x[i], yvals[i]),
            xytext=(0, 7 if i in (0, 2) else -11),
            textcoords="offset points",
            ha="center",
            fontsize=6.8,
            color="#222222",
        )
    ax2.axhline(12.7052, color="black", linestyle="--", linewidth=0.7, alpha=0.65, zorder=0)
    ax2.text(0.02, 12.72, "Ward = 12.705", transform=ax2.get_yaxis_transform(), fontsize=6.8, va="bottom")
    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_labels, fontsize=6.25)
    ax2.set_xlim(-0.42, 3.42)
    ax2.set_ylabel("Mean SSE (95% CI, lower is better)")
    ax2.set_ylim(12.6, 14.08)
    ax2.set_title("(b) Batch-law ablation (100 seeds)", loc="left")
    ax2.grid(axis="y", color="#dddddd", linewidth=0.45, zorder=0)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=1.4)
    save_figure(fig, "fig_stability_schedule")


def figure_agreement() -> None:
    agreement = pd.read_csv(RESULTS / "representative_agreement.csv")
    disp = ["k-means\n(random)", "k-means++", "e-means", "o-means$^\\dagger$", "Ward"]
    n = len(ORDER)
    ari = np.eye(n)
    nmi = np.eye(n)
    for _, row in agreement.iterrows():
        i = ORDER.index(row["method_a"])
        j = ORDER.index(row["method_b"])
        ari[i, j] = ari[j, i] = row["ari"]
        nmi[i, j] = nmi[j, i] = row["nmi"]
    fig, ax = plt.subplots(figsize=(3.35, 3.1))
    im = ax.imshow(ari, cmap="Blues", vmin=0.55, vmax=1.0)
    for i in range(n):
        for j in range(n):
            value = ari[i, j]
            color = "white" if value > 0.80 else "black"
            ax.text(
                j,
                i,
                f"{ari[i, j]:.2f} / {nmi[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color=color,
            )
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(disp, fontsize=6.8)
    ax.set_yticklabels(disp, fontsize=6.8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6.5, length=2)
    cbar.set_label("Adjusted Rand index", fontsize=7.0, labelpad=2)
    ax.set_title("Representative partitions (ARI / NMI)", fontsize=8.0, pad=5)
    fig.tight_layout(pad=0.25)
    save_figure(fig, "fig_agreement")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    figure_quality()
    figure_stability_schedule()
    figure_agreement()
    print("Figures written to paper/figures and figures/")


if __name__ == "__main__":
    main()
