"""Hierarchical-clustering analysis and publication-quality dendrograms.

Produces:
  * figures/fig_ward_dendrogram.{pdf,png}
  * figures/fig_linkage_dendrograms.{pdf,png}
  * paper/figures/ (copies for the manuscript)
  * results/hierarchical_assignments.csv
  * results/hierarchical_analysis.json

The Ward cut is derived from the linkage matrix: for k clusters the height
must lie between the k-th and (k+1)-th largest merge distances.  The cut used
for colouring is the midpoint of that interval, so exactly six clusters are
highlighted.  This is the reproducible replacement for the hard-coded
``axhline(1.7)`` in the legacy notebook.
"""

from __future__ import annotations

import json
import shutil

from _common import FIGURES, PAPER, RESULTS, write_json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Embed TrueType fonts in the PDFs (required for conference-ready vector
# figures; matplotlib's default Type-3 PDF fonts are not acceptable).
matplotlib.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "savefig.dpi": 300,
    }
)
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import AgglomerativeClustering

from cerealbench.data import prepare_data
from cerealbench.metrics import recompute_sse, silhouette_score

LINKAGES = ("ward", "average", "complete", "single")
# Distinct colours; fixed order corresponds to decreasing cluster size.
COLORS = ("#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#0072B2", "#D55E00")
GREY = "#8C8C8C"


def _canonical_labels(fcluster_labels: np.ndarray) -> np.ndarray:
    """Relabel 1-based fcluster output by decreasing cluster size."""
    unique, counts = np.unique(fcluster_labels, return_counts=True)
    order = unique[np.argsort(-counts, kind="stable")]
    mapping = {int(old): new for new, old in enumerate(order)}
    return np.array([mapping[int(v)] for v in fcluster_labels], dtype=int)


def _cut_threshold(Z: np.ndarray, k: int) -> float:
    """A height in (Z[-k, 2], Z[-k+1, 2]) that yields exactly k clusters."""
    if not 2 <= k < len(Z) + 1:
        raise ValueError("k out of range")
    lo, hi = float(Z[-k, 2]), float(Z[-k + 1, 2])
    # Midpoint is safely inside the interval unless the two heights coincide.
    if lo == hi:
        return lo * (1.0 + 1e-9)
    return 0.5 * (lo + hi)


def _leaf_sets(Z: np.ndarray, n: int) -> dict[int, set[int]]:
    """Leaf indices below every node of a SciPy linkage matrix."""
    members: dict[int, set[int]] = {i: {i} for i in range(n)}
    for i in range(n - 1):
        a, b = int(Z[i, 0]), int(Z[i, 1])
        members[n + i] = members[a] | members[b]
    return members


def _link_colors(Z: np.ndarray, cluster: np.ndarray, members: dict[int, set[int]]) -> callable:
    """Colour links that stay inside one cluster; grey above the cut."""
    def color(node: int) -> str:
        labels = {int(cluster[i]) for i in members[int(node)]}
        if len(labels) == 1:
            return COLORS[next(iter(labels)) % len(COLORS)]
        return GREY

    return color


def _plot_ward(names: np.ndarray, X: np.ndarray, Z: np.ndarray, threshold: float, cluster: np.ndarray):
    n = len(names)
    sizes = np.bincount(cluster, minlength=6)
    members = _leaf_sets(Z, n)
    link_color = _link_colors(Z, cluster, members)
    # A tall portrait figure keeps all 77 names readable.
    fig, ax = plt.subplots(figsize=(10.4, 11.4))
    dendrogram(
        Z,
        labels=names,
        orientation="left",
        leaf_font_size=8.2,
        link_color_func=link_color,
        above_threshold_color=GREY,
        ax=ax,
    )
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(
        threshold + 0.035,
        76.0,
        f"cut at h = {threshold:.3f}\n$\\Rightarrow$ six clusters",
        fontsize=8.6,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.95},
    )
    ax.set_xlabel("Ward merge distance (increase in within-cluster SSE)", fontsize=9.5)
    ax.set_title(
        "Ward dendrogram of 77 breakfast cereals\n"
        "nine Min–Max-scaled nutritional features; Euclidean distance",
        fontsize=12.5,
        pad=12,
    )
    handles = [
        Patch(facecolor=COLORS[c], edgecolor="none", label=f"C{c}  (n={int(sizes[c])})")
        for c in range(6)
    ]
    ax.legend(
        handles=handles,
        title="Coloured branches: six clusters (Ward cut)",
        loc="upper center",
        bbox_to_anchor=(0.52, -0.068),
        ncol=6,
        frameon=False,
        fontsize=8.4,
        title_fontsize=8.6,
        handlelength=1.0,
        columnspacing=1.25,
        handletextpad=0.4,
    )
    ax.tick_params(axis="y", length=2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.12)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig_ward_dendrogram.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIGURES / "fig_ward_dendrogram.png", bbox_inches="tight", pad_inches=0.04, dpi=240)
    plt.close(fig)

    # High-resolution copy for the repository README / slide decks.
    fig, ax = plt.subplots(figsize=(11.0, 12.0))
    dendrogram(
        Z,
        labels=names,
        orientation="left",
        leaf_font_size=8.8,
        link_color_func=link_color,
        above_threshold_color=GREY,
        ax=ax,
    )
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.0)
    ax.text(threshold + 0.04, 76.0, f"cut h = {threshold:.3f}: six clusters", fontsize=9.0, va="top")
    ax.set_xlabel("Ward merge distance (increase in within-cluster SSE)", fontsize=10)
    ax.set_title("Ward dendrogram — 77 breakfast cereals, 9 Min–Max-scaled features", fontsize=13.5, pad=12)
    ax.legend(
        handles=[Patch(facecolor=COLORS[c], edgecolor="none", label=f"C{c} (n={int(sizes[c])})") for c in range(6)],
        title="Ward clusters (k=6)",
        loc="upper center",
        bbox_to_anchor=(0.52, -0.055),
        ncol=6,
        frameon=False,
        fontsize=8.8,
        title_fontsize=9.2,
        handlelength=1.0,
        columnspacing=1.3,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", color="#E5E5E5", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.91, bottom=0.11)
    fig.savefig(FIGURES / "ward_dendrogram_highres.png", bbox_inches="tight", pad_inches=0.04, dpi=220)
    plt.close(fig)


def _plot_linkages(X: np.ndarray, Zs: dict[str, np.ndarray], cuts: dict[str, float], clusters: dict[str, np.ndarray]):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.9))
    for ax, method in zip(axes.ravel(), LINKAGES):
        Z = Zs[method]
        cluster = clusters[method]
        members = _leaf_sets(Z, len(X))
        dendrogram(
            Z,
            orientation="top",
            no_labels=True,
            color_threshold=0,
            link_color_func=_link_colors(Z, cluster, members),
            above_threshold_color=GREY,
            ax=ax,
        )
        ax.axhline(cuts[method], color="black", linestyle="--", linewidth=0.9)
        sse = recompute_sse(X, cluster)
        sil = silhouette_score(X, cluster)
        sizes = np.bincount(cluster, minlength=6)
        ax.set_title(
            f"{method.capitalize()} linkage — SSE {sse:.3f}, silhouette {sil:.3f}\n"
            f"cut h = {cuts[method]:.3f}; sizes {'/'.join(map(str, sizes.tolist()))}",
            fontsize=9.2,
            pad=5,
        )
        ax.set_xlabel("Cereals grouped by merge order", fontsize=8)
        ax.set_ylabel("Merge distance", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.45)
        ax.set_axisbelow(True)
    fig.suptitle(
        "Linkage changes the six-cluster hierarchy\n"
        "same 77×9 Min–Max matrix; colours mark the six subtrees below each cut (grey links merge clusters)",
        fontsize=11.2,
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=1.2, w_pad=1.2)
    fig.savefig(FIGURES / "fig_linkage_dendrograms.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIGURES / "fig_linkage_dendrograms.png", bbox_inches="tight", pad_inches=0.04, dpi=220)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    data = prepare_data("median")
    X = data.X
    names = data.names
    n, d = X.shape
    k = 6

    Zs: dict[str, np.ndarray] = {}
    cuts: dict[str, float] = {}
    clusters: dict[str, np.ndarray] = {}
    stats = []
    for method in LINKAGES:
        Z = linkage(X, method=method, metric="euclidean")
        threshold = _cut_threshold(Z, k)
        raw = fcluster(Z, t=threshold, criterion="distance").astype(int)
        cluster = _canonical_labels(raw)
        if len(np.unique(cluster)) != k:
            raise RuntimeError(f"{method}: cut yielded {len(np.unique(cluster))} clusters, expected {k}")
        Zs[method] = Z
        cuts[method] = threshold
        clusters[method] = cluster
        # For Ward, compare with scikit-learn's independent implementation.
        compare = None
        if method == "ward":
            sk = AgglomerativeClustering(n_clusters=k, linkage="ward", metric="euclidean").fit(X)
            compare = float(adjusted_rand_score(sk.labels_, cluster))
            if compare < 0.999:
                raise RuntimeError(f"Ward scipy/sklearn assignments disagree: ARI={compare}")
        sizes = np.bincount(cluster, minlength=k)
        stats.append(
            {
                "linkage": method,
                "cut_height": threshold,
                "sse": recompute_sse(X, cluster),
                "silhouette": silhouette_score(X, cluster),
                "cluster_sizes": sizes.tolist(),
                "min_cluster_size": int(sizes.min()),
                "ward_sklearn_ari": compare,
                "cophenetic_correlation": float(cophenet(Z, pdist(X))[0]),
            }
        )
    # Save assignments (all four linkages; canonical ids by decreasing size).
    assignment = pd.DataFrame({"name": names})
    for method in LINKAGES:
        assignment[f"{method}_cluster"] = clusters[method]
        assignment[f"{method}_cluster_size"] = np.bincount(clusters[method], minlength=k)[clusters[method]]
    assignment.to_csv(RESULTS / "hierarchical_assignments.csv", index=False)

    # Compare our dendrogram cut assignments with the saved Ward table used in
    # the paper.  This guards against a silently different leaf ordering/cut.
    linkage_table = pd.read_csv(RESULTS / "linkage.csv").set_index("linkage")
    for row in stats:
        ref = linkage_table.loc[row["linkage"]]
        if abs(ref["sse"] - row["sse"]) > 1e-6 or abs(ref["silhouette"] - row["silhouette"]) > 1e-6:
            raise RuntimeError(f"{row['linkage']}: dendrogram cut does not match saved linkage metrics")

    # Cluster colour should agree with the canonical Ward table used for the
    # composition table (cluster ids sorted by decreasing size).
    saved_ward = np.load(RESULTS / "linkage_labels.npz")["ward"].astype(int)
    if adjusted_rand_score(saved_ward, clusters["ward"]) < 0.999:
        raise RuntimeError("Ward dendrogram clusters disagree with linkage_labels.npz")

    result = {
        "n": int(n),
        "d": int(d),
        "k": k,
        "metric": "euclidean",
        "ward_cut_rule": "midpoint between the 6th and 5th largest Ward merge heights; yields exactly six clusters",
        "linkages": stats,
        "figures": ["fig_ward_dendrogram.pdf", "fig_ward_dendrogram.png", "fig_linkage_dendrograms.pdf", "fig_linkage_dendrograms.png", "ward_dendrogram_highres.png"],
        "notes": [
            "Coloured links lie entirely inside one of the six clusters; grey links merge clusters above the cut.",
            "Ward cut assignments match scikit-learn AgglomerativeClustering (ARI=1) and the saved linkage table.",
        ],
    }
    write_json(RESULTS / "hierarchical_analysis.json", result)

    _plot_ward(names, X, Zs["ward"], cuts["ward"], clusters["ward"])
    _plot_linkages(X, Zs, cuts, clusters)

    for fname in ("fig_ward_dendrogram.pdf", "fig_linkage_dendrograms.pdf"):
        shutil.copy2(FIGURES / fname, PAPER / "figures" / fname)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
