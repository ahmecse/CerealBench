"""End-to-end artifact audit for CerealBench.

Checks that the reported numbers have the expected shape, that experimental
outputs are complete and finite, that the PDF is a valid ICML-style preprint
with the main body within eight pages, and that every citation key resolves.
Run after scripts/run_all.py and the LaTeX build.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

from _common import PAPER, RESULTS, ROOT, write_json

import numpy as np
import pandas as pd

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(condition), detail))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    main_df = pd.read_csv(RESULTS / "main_median.csv")
    check("main: 500 rows (5 methods x 100 seeds)", len(main_df) == 500, str(len(main_df)))
    check("main: 100 seeds per method", (main_df.groupby("method").size() == 100).all())
    check("main: no non-finite SSE/silhouette", np.isfinite(main_df[["sse", "silhouette"]]).all().all())
    check("main: all runs have six non-empty clusters", (main_df["n_nonempty"] == 6).all())
    check("main: all SSE non-negative", (main_df["sse"] >= 0).all())
    check("main: all silhouette in [-1,1]", ((main_df["silhouette"] >= -1) & (main_df["silhouette"] <= 1)).all())

    labels = np.load(RESULTS / "main_labels_median.npz")
    check("main labels: 500 arrays", len(labels.files) == 500, str(len(labels.files)))

    linkage = pd.read_csv(RESULTS / "linkage.csv")
    check("linkage: four linkages", set(linkage["linkage"]) == {"ward", "average", "complete", "single"}, str(sorted(linkage["linkage"])))

    sub = pd.read_csv(RESULTS / "subsample_stability.csv")
    check("subsample: five methods", len(sub) == 5 and set(sub["method"]) == {"kmeans_random", "kmeans_pp", "emeans", "omeans", "ward"})
    check("subsample: ARI means in [0,1]", ((sub["mean_pairwise_ari"] >= 0) & (sub["mean_pairwise_ari"] <= 1)).all())
    sub_metrics = pd.read_csv(RESULTS / "subsample_metrics.csv")
    check("subsample metrics: 500 rows", len(sub_metrics) == 500, str(len(sub_metrics)))
    sub_labels = np.load(RESULTS / "subsample_labels.npz")
    check("subsample labels: indices + 5x100", len(sub_labels.files) == 6, str(len(sub_labels.files)))

    missing = pd.read_csv(RESULTS / "missing_sensitivity_runs.csv")
    check("missing sensitivity: 750 rows", len(missing) == 750, str(len(missing)))
    check("missing sensitivity: three scenarios x 50 seeds", missing.groupby("impute")["seed"].nunique().eq(50).all())

    sched = pd.read_csv(RESULTS / "schedule_ablation.csv")
    check("schedule: 400 rows", len(sched) == 400, str(len(sched)))
    sched_sum = pd.read_csv(RESULTS / "schedule_ablation_summary.csv")
    check("schedule: four arms", len(sched_sum) == 4)

    epoch = pd.read_csv(RESULTS / "epoch_budget.csv")
    check("epoch: 300 rows", len(epoch) == 300, str(len(epoch)))
    ksens = pd.read_csv(RESULTS / "k_sensitivity.csv")
    check("k sensitivity: 900 rows", len(ksens) == 900, str(len(ksens)))

    runtime = pd.read_csv(RESULTS / "runtime.csv")
    raw_runtime = pd.read_csv(RESULTS / "runtime_raw.csv")
    check("runtime: eight methods", len(runtime) == 8, str(len(runtime)))
    check("runtime raw: 960 rows", len(raw_runtime) == 960, str(len(raw_runtime)))
    check("runtime: positive medians", (runtime["median_ms"] > 0).all())

    agreement = pd.read_csv(RESULTS / "representative_agreement.csv")
    check("agreement: 10 pairs", len(agreement) == 10, str(len(agreement)))
    check("agreement: ARI and NMI in [0,1]", ((agreement[["ari", "nmi"]] >= 0) & (agreement[["ari", "nmi"]] <= 1)).all().all())

    # Primary quality claims against the generated summary.
    summary = pd.read_csv(RESULTS / "main_summary.csv").set_index("method")
    check("Ward SSE = 12.705", abs(summary.loc["ward", "sse_mean"] - 12.705197) < 5e-5, f"{summary.loc['ward','sse_mean']:.6f}")
    check("e-means SSE mean = 13.508", abs(summary.loc["emeans", "sse_mean"] - 13.5080776) < 5e-5, f"{summary.loc['emeans','sse_mean']:.6f}")
    check("o-means SSE mean = 13.773", abs(summary.loc["omeans", "sse_mean"] - 13.7734212) < 5e-5, f"{summary.loc['omeans','sse_mean']:.6f}")
    check("Ward has lowest mean SSE", summary["sse_mean"].idxmin() == "ward")
    check("Ward has highest mean silhouette", summary["sil_mean"].idxmax() == "ward")
    check("e-means has lowest stochastic SSE mean", summary.loc[["kmeans_random", "kmeans_pp", "emeans", "omeans"], "sse_mean"].idxmin() == "emeans")

# Hierarchical dendrogram analysis (Appendix D, Figure 3; linkage comparison in repository).
    hier_path = RESULTS / "hierarchical_analysis.json"
    check("hierarchical analysis record exists", hier_path.exists())
    if hier_path.exists():
        hier = json.loads(hier_path.read_text(encoding="utf-8"))
        ward = next((r for r in hier["linkages"] if r["linkage"] == "ward"), None)
        check("hierarchical: Ward cut yields sizes 22,19,17,11,5,3", bool(ward and ward["cluster_sizes"] == [22, 19, 17, 11, 5, 3]), str(ward.get("cluster_sizes") if ward else None))
        check("hierarchical: Ward dendrogram matches scikit-learn (ARI=1)", bool(ward and ward["ward_sklearn_ari"] == 1.0))
        check("hierarchical: all four dendrogram assets exist", all((ROOT / "figures" / n).exists() for n in ("fig_ward_dendrogram.pdf", "fig_ward_dendrogram.png", "fig_linkage_dendrograms.pdf", "fig_linkage_dendrograms.png", "ward_dendrogram_highres.png")))
    assignments = pd.read_csv(RESULTS / "hierarchical_assignments.csv")
    check("hierarchical assignments: 77 rows x 4 linkages", len(assignments) == 77 and sum(c.endswith("_cluster") for c in assignments.columns) == 4)

    # GPU reference assets and completed five-seed run evidence.
    gpu_ref = ROOT / "gpu" / "o_means_ref"
    expected_gpu = {
        "o_means.py": "32579141523d15655cade49f319ae8122cf2223a60190e5fc19308f737c8421f",
        "schedule.py": "0f784b99f4ce7112fb4c9f2e4bcf5364c831dc677e4672d26b280598a76e21c2",
        "triton_kernels.py": "56965e8a3a7477700b34d7df479aba6ee50638a8bc69ecc46846d75d361b7c94",
        "triton_two_level.py": "1769d19a45328a58b9677003da3945c16fdc9d8f88de4aec8c5c9a305f110836",
    }
    check("GPU: reference o-means sources vendored with pinned hashes", all((gpu_ref / n).exists() and sha256(gpu_ref / n) == h for n, h in expected_gpu.items()))
    check("GPU: preflight and GPU runner scripts present", all((ROOT / "scripts" / n).exists() for n in ("gpu_check.py", "run_gpu_omeans.py", "run_gpu_emeans.py", "_gpu_common.py")))
    check("GPU: setup guide and requirements present", (ROOT / "gpu" / "README.md").exists() and (ROOT / "gpu" / "requirements-gpu.txt").exists() and (gpu_ref / "LICENSE").exists())
    for rel in (
        "results/gpu_omeans/omeans_gpu_runs.csv",
        "results/gpu_emeans/emeans_gpu_runs.csv",
        "results/gpu_logs/environment.txt",
        "results/gpu_logs/gpu_check.log",
        "results/gpu_logs/nvidia_smi.txt",
        "results/gpu_summary.json",
        "results/gpu_comparison.csv",
        "notes/gpu_verification.md",
    ):
        check(f"GPU result artifact exists: {rel}", (ROOT / rel).exists() and (ROOT / rel).stat().st_size > 0)
    gpu_summary_path = RESULTS / "gpu_summary.json"
    if gpu_summary_path.exists():
        gpu_summary = json.loads(gpu_summary_path.read_text(encoding="utf-8"))
        gpu_o = gpu_summary.get("omeans_gpu", {})
        gpu_e = gpu_summary.get("emeans_gpu", {})
        check("GPU: all five o-means seeds returned six non-empty clusters", gpu_o.get("all_six_nonempty") is True and gpu_o.get("min_cluster_size_min", 0) >= 1)
        check("GPU: all five e-means seeds returned six non-empty clusters", gpu_e.get("all_six_nonempty") is True and gpu_e.get("min_cluster_size_min", 0) >= 1)
        check("GPU: o-means mean SSE matches reported 14.095", abs(gpu_o.get("mean_sse", 0.0) - 14.0946) < 0.001, str(gpu_o.get("mean_sse")))
        check("GPU: e-means mean SSE matches reported 13.101", abs(gpu_e.get("mean_sse", 0.0) - 13.1011) < 0.001, str(gpu_e.get("mean_sse")))
        check("GPU: environment recorded RTX 4060 Ti and torch 2.11.0+cu128", gpu_summary.get("gpu_environment", {}).get("gpu") == "NVIDIA GeForce RTX 4060 Ti" and gpu_summary.get("gpu_environment", {}).get("torch") == "2.11.0+cu128")

    # o-means CPU-port validation record (Appendix B).
    validation_path = RESULTS / "omeans_validation.json"
    check("o-means validation record exists", validation_path.exists())
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        check("o-means: schedules match reference for T=1,2,5,10,20", bool(validation.get("all_schedules_match")))
        audit = validation.get("dense_limit_audit", {})
        check("o-means: 13 of 15 no-revival throughput runs match e-means SSE", audit.get("no_revival_runs_compared") == 15 and audit.get("identical_sse_within_1e-5") == 13, str(audit))

    # Data checks.
    data_hash = sha256(ROOT / "data" / "cereal.csv")
    check("data SHA-256 matches manuscript", data_hash == "2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f", data_hash)
    raw = pd.read_csv(ROOT / "data" / "cereal.csv")
    check("data: 77 rows x 16 columns", raw.shape == (77, 16), str(raw.shape))

    # Required artifacts.
    required = [
        PAPER / "main.pdf",
        PAPER / "main.tex",
        PAPER / "references.bib",
        PAPER / "icml2026.sty",
        PAPER / "icml2026.bst",
        PAPER / "forloop.sty",
        PAPER / "figures" / "fig_quality.pdf",
        PAPER / "figures" / "fig_stability_schedule.pdf",
        PAPER / "figures" / "fig_ward_dendrogram.pdf",
        PAPER / "figures" / "fig_linkage_dendrograms.pdf",
        PAPER / "tables" / "tab_gpu.tex",
    ]
    for p in required:
        check(f"artifact exists: {p.relative_to(ROOT)}", p.exists() and p.stat().st_size > 0)

    # PDF / LaTeX audit.
    try:
        import pymupdf
    except ImportError:
        pymupdf = None
    if pymupdf is not None and (PAPER / "main.pdf").exists():
        doc = pymupdf.open(PAPER / "main.pdf")
        full_text = "\n".join(page.get_text() for page in doc)
        page_positions: dict[str, tuple[int, float]] = {}
        for i, page in enumerate(doc):
            for block in page.get_text("blocks"):
                t = " ".join(block[4].split())
                for key in ("6. Conclusion", "Broader Impact Statement", "References"):
                    if t.startswith(key):
                        page_positions.setdefault(key, (i + 1, float(block[1])))
        check("PDF: exactly 14 pages (hard maximum)", len(doc) == 14, str(len(doc)))
        check("PDF: preprint notice present", "Preprint" in full_text)
        check("PDF: GPU reference verification appendix present", "GPU reference verification" in full_text and "RTX 4060 Ti" in full_text)
        check("PDF: no pending-GPU language remains", "pending" not in full_text.lower())
        check("PDF: no unresolved references", "??" not in full_text, "found ??")
        check("PDF: no unresolved [??]", "[?]" not in full_text and "undefined" not in full_text)
        check("PDF: letter page size", all(abs(p.rect.width - 612) < 1 and abs(p.rect.height - 792) < 1 for p in doc))
        check("PDF: metadata title present", "CerealBench" in (doc.metadata.get("title") or ""), str(doc.metadata.get("title")))
        check("PDF: metadata author present", "Ahmed Shmels Muhe" in (doc.metadata.get("author") or ""), str(doc.metadata.get("author")))
        if "6. Conclusion" in page_positions:
            check("PDF: Conclusion starts on page 8", page_positions["6. Conclusion"][0] == 8, str(page_positions["6. Conclusion"]))
        if "Broader Impact Statement" in page_positions:
            check("PDF: main body ends by page 8 (impact statement starts page 9)", page_positions["Broader Impact Statement"][0] == 9, str(page_positions["Broader Impact Statement"]))
        check("PDF: References start on page 9", page_positions.get("References", (0, 0))[0] == 9, str(page_positions.get("References")))
        unembedded = set()
        fonts = set()
        for page in doc:
            for f in page.get_fonts(full=True):
                fonts.add(f[3])
                if f[1] in ("n/a", ""):
                    unembedded.add(f[3])
        check("PDF: all fonts embedded", len(unembedded) == 0, str(sorted(unembedded)))
        check("PDF: three figure captions present", all(f"Figure {i}." in full_text for i in (1, 2, 3)))
        check("PDF: Ward dendrogram caption present", "Ward dendrogram for the 77 cereals" in full_text)
        check("PDF: GPU table caption present", "GPU reference verification on shared seeds 0 to 4" in full_text)
        page_count = len(doc)
    else:
        page_count = 0
        check("PDF audit available", False, "pymupdf not installed or PDF missing")

    # LaTeX log.
    log_path = PAPER / "main.log"
    if log_path.exists():
        log = log_path.read_text(encoding="utf-8", errors="ignore")
        check("LaTeX: no overfull boxes", "Overfull \\hbox" not in log and "Overfull \\vbox" not in log)
        check("LaTeX: no warnings", "LaTeX Warning" not in log)
        check("LaTeX: no undefined citations", "undefined citations" not in log)
        check("LaTeX: no undefined references", "undefined references" not in log)
        check("LaTeX: no errors", "! LaTeX Error" not in log and "Fatal error" not in log)
        check("LaTeX: output page count matches PDF", f"Output written on main.pdf ({page_count} pages" in log, f"PDF={page_count}")

    # Every citation key resolves.  Prefer the compiled .aux; fall back to
    # parsing main.tex and main.bbl in a clean source checkout without LaTeX
    # intermediates, so citation resolution is still audited.
    aux_path = PAPER / "main.aux"
    if aux_path.exists():
        aux = aux_path.read_text(encoding="utf-8", errors="ignore")
        cited = set()
        for m in re.finditer(r"\\citation\{([^}]*)\}", aux):
            cited.update(k.strip() for k in m.group(1).split(","))
        cited.discard("")
        bibcite = set(re.findall(r"\\bibcite\{([^}]*)\}", aux))
    else:
        tex = (PAPER / "main.tex").read_text(encoding="utf-8", errors="ignore")
        cited = set()
        for m in re.finditer(r"\\cite[pt]?\{([^}]*)\}", tex):
            for k in m.group(1).split(","):
                k = k.strip()
                # Ignore the \renewcommand{\cite} definition in the preamble.
                if k and not k.startswith("#"):
                    cited.add(k)
        cited.discard("")
        bbl = (PAPER / "main.bbl").read_text(encoding="utf-8", errors="ignore")
        bibcite = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}", bbl))
    missing_keys = sorted(cited - bibcite)
    check("BibTeX: every cited key resolved", len(missing_keys) == 0, str(missing_keys))
    check("BibTeX: at least 15 references cited", len(bibcite) >= 15, str(len(bibcite)))

    passed = sum(1 for _, ok, _ in CHECKS if ok)
    failed = [c for c in CHECKS if not c[1]]
    print(f"Artifact audit: {passed}/{len(CHECKS)} checks passed, {len(failed)} failed")
    for name, ok, detail in CHECKS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not ok else ""))
    write_json(
        RESULTS / "artifact_audit.json",
        {
            "passed": passed,
            "total": len(CHECKS),
            "failed": [{"name": n, "detail": d} for n, ok, d in failed],
            "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in CHECKS],
            "pdf_pages": page_count,
        },
    )
    (RESULTS / "artifact_audit.txt").write_text(
        "\n".join(
            [f"Artifact audit: {passed}/{len(CHECKS)} checks passed, {len(failed)} failed"]
            + [f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not ok else "") for name, ok, detail in CHECKS]
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
