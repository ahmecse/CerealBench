#!/usr/bin/env python3
"""Lightweight integrity audit for the repository and project site.

Run from the repository root with the CerealBench requirements installed:

    python verify_repo.py

Checks local links in README.md and docs/index.html, paper/Overleaf/GPU/release
assets, the ICML-formatted PDF, and the absence of hard-coded local paths in
maintained code.
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    # README local links.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    body = re.sub(r"```.*?```", "", readme, flags=re.S)
    bad_links = []
    for m in re.finditer(r"\]\(([^)]+)\)", body):
        target = m.group(1).strip().split("#")[0]
        if not target or target.startswith(("http://", "https://", "mailto:", "/")):
            continue
        if not (ROOT / target).exists():
            bad_links.append(target)
    check("README local links resolve", not bad_links, str(bad_links[:8]))

    # Project website local assets/links.
    site = ROOT / "docs" / "index.html"
    if site.exists():
        html = site.read_text(encoding="utf-8")
        bad_site = []
        for m in re.finditer(r'(?:href|src)="([^"]+)"', html):
            target = m.group(1).strip().split("#")[0].split("?")[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "data:", "/")):
                continue
            if not (ROOT / "docs" / target).exists():
                bad_site.append(target)
        check("website local links and assets resolve", not bad_site, str(bad_site[:8]))
        check("website references paper, Overleaf and GPU bundle", all(x in html for x in ("assets/CerealBench.pdf", "assets/CerealBench_Overleaf.zip", "assets/CerealBench_GPU.zip")))
        check("website reports the completed GPU reference check", "GPU reference check complete" in html and "pending" not in html.lower())
    else:
        check("website index exists", False)

    required = [
        "README.md",
        "CITATION.cff",
        "requirements.txt",
        "CerealBench.pdf",
        "CerealBench_Overleaf.zip",
        "CerealBench_GPU.zip",
        "CerealBench.bib",
        "docs/index.html",
        "docs/styles.css",
        "docs/script.js",
        "docs/assets/CerealBench.pdf",
        "docs/assets/CerealBench_Overleaf.zip",
        "docs/assets/CerealBench_GPU.zip",
        "docs/assets/CerealBench.bib",
        "docs/assets/fig_pipeline.svg",
        "docs/assets/fig_ward_dendrogram.png",
        "docs/assets/pipeline.html",
        "CerealBench/paper/main.tex",
        "CerealBench/paper/main.pdf",
        "CerealBench/paper/icml2026.sty",
        "CerealBench/paper/icml2026.bst",
        "CerealBench/paper/forloop.sty",
        "CerealBench/figures/fig_ward_dendrogram.png",
        "CerealBench/figures/fig_ward_dendrogram.pdf",
        "CerealBench/figures/fig_linkage_dendrograms.png",
        "CerealBench/figures/fig_linkage_dendrograms.pdf",
        "CerealBench/results/hierarchical_analysis.json",
        "CerealBench/results/gpu_omeans/omeans_gpu_runs.csv",
        "CerealBench/results/gpu_emeans/emeans_gpu_runs.csv",
        "CerealBench/results/gpu_logs/environment.txt",
        "CerealBench/results/gpu_logs/gpu_check.log",
        "CerealBench/results/gpu_summary.json",
        "CerealBench/results/gpu_comparison.csv",
        "CerealBench/notes/gpu_verification.md",
        "CerealBench/paper/tables/tab_gpu.tex",
        "CerealBench/gpu/README.md",
        "CerealBench/gpu/RUN_GPU_SERVER.md",
        "CerealBench/gpu/REFERENCE.md",
        "CerealBench/gpu/requirements-gpu.txt",
        "CerealBench/gpu/requirements-py310.txt",
        "CerealBench/gpu/setup_gpu_env.sh",
        "CerealBench/gpu/run_all_gpu.sh",
        "CerealBench/gpu/o_means_ref/o_means.py",
        "CerealBench/gpu/o_means_ref/LICENSE",
        "CerealBench/scripts/run_gpu_omeans.py",
        "CerealBench/scripts/run_gpu_emeans.py",
        "CerealBench/scripts/gpu_check.py",
    ]
    missing = [p for p in required if not (ROOT / p).exists()]
    check("all key release/site/GPU assets exist", not missing, str(missing))

    # Mirrored download assets must be the same files.
    mirrors = [
        ("CerealBench.pdf", "CerealBench/paper/main.pdf"),
        ("CerealBench.pdf", "docs/assets/CerealBench.pdf"),
        ("CerealBench_Overleaf.zip", "docs/assets/CerealBench_Overleaf.zip"),
        ("CerealBench_GPU.zip", "docs/assets/CerealBench_GPU.zip"),
        ("CerealBench.bib", "docs/assets/CerealBench.bib"),
    ]
    for a, b in mirrors:
        check(f"mirrored asset matches: {a} == {b}", sha(ROOT / a) == sha(ROOT / b))

    # Source figure mirrors on the site.
    for fig in ("fig_ward_dendrogram.png", "fig_linkage_dendrograms.png", "fig_quality.png", "fig_stability_schedule.png"):
        check(f"site figure matches source: {fig}", sha(ROOT / "CerealBench/figures" / fig) == sha(ROOT / "docs/assets" / fig))

    # Archives.
    try:
        with zipfile.ZipFile(ROOT / "CerealBench_Overleaf.zip") as z:
            names = set(z.namelist())
            needed = {"main.tex", "references.bib", "icml2026.sty", "icml2026.bst", "forloop.sty", "main.bbl", "README_OVERLEAF.md"}
            check("Overleaf zip contains complete ICML source", needed <= names, str(sorted(needed - names)))
            check("Overleaf zip has figures and tables", any(n.startswith("figures/") for n in names) and any(n.startswith("tables/") for n in names))
            check("Overleaf zip includes GPU results section and compact tables", "tables/tab_gpu.tex" in names and "figures/fig_ward_dendrogram.pdf" in names and "RTX 4060 Ti" in z.read("main.tex").decode("utf-8", "ignore"))
            check("Overleaf zip integrity", z.testzip() is None)
        with zipfile.ZipFile(ROOT / "CerealBench_GPU.zip") as z:
            names = set(z.namelist())
            needed = {"CerealBench/RUN_GPU_SERVER.md", "CerealBench/gpu/setup_gpu_env.sh", "CerealBench/gpu/run_all_gpu.sh", "CerealBench/gpu/requirements-py310.txt", "CerealBench/gpu/o_means_ref/o_means.py", "CerealBench/scripts/run_gpu_omeans.py"}
            check("GPU zip contains ready-to-run scripts and reference", needed <= names, str(sorted(needed - names)))
            check("GPU zip contains completed rows, logs, and verification note", {"CerealBench/results/gpu_omeans/omeans_gpu_runs.csv", "CerealBench/results/gpu_emeans/emeans_gpu_runs.csv", "CerealBench/results/gpu_logs/environment.txt", "CerealBench/notes/gpu_verification.md"} <= names)
            check("GPU zip integrity", z.testzip() is None)
    except Exception as exc:  # pragma: no cover - audit output
        check("release archives readable", False, str(exc))

    # PDF audit.
    try:
        import pymupdf

        doc = pymupdf.open(ROOT / "CerealBench/paper/main.pdf")
        full = "\n".join(p.get_text() for p in doc)
        check("paper is 14 pages (hard maximum)", len(doc) == 14, str(len(doc)))
        check("paper has Ward dendrogram caption", "Ward dendrogram for the 77 cereals" in full)
        check("paper reports completed GPU reference verification", "GPU reference verification" in full and "RTX 4060 Ti" in full and "pending" not in full.lower())
        check("paper has no unresolved references", "??" not in full)
        check("paper metadata has author", "Ahmed Shmels Muhe" in (doc.metadata.get("author") or ""))
        impact_page = None
        for i, page in enumerate(doc):
            for b in page.get_text("blocks"):
                if " ".join(b[4].split()).startswith("Broader Impact Statement"):
                    impact_page = i + 1
        check("main body ends by page 8 (impact statement starts page 9)", impact_page == 9, str(impact_page))
        check("paper contains no stale 7-page/plainnat wording", "plainnat" not in full and "7-page main body" not in full)
    except ImportError:
        check("PyMuPDF available for PDF audit", False, "pip install pymupdf")

    # Maintained code must not contain hard-coded user paths.
    scanned = []
    for p in (ROOT / "CerealBench").rglob("*"):
        if not p.is_file() or any(part in {"vendor", "__pycache__", "results"} for part in p.parts):
            continue
        if p.suffix.lower() not in {".py", ".tex", ".json", ".yml", ".yaml", ".sh"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for needle in ("C:\\Users\\ahme1", "C:\\Users\\ahmec", "Downloads\\Compressed"):
            if needle in text:
                scanned.append((str(p.relative_to(ROOT)), needle))
    check("maintained code has no hard-coded local user paths", not scanned, str(scanned[:5]))
    check("no nested Git metadata inside the project", not any(p.name == ".git" and p.is_dir() for p in (ROOT / "CerealBench").rglob("*")))

    passed = sum(1 for _, ok, _ in CHECKS if ok)
    print(f"Repository audit: {passed}/{len(CHECKS)} checks passed")
    for name, ok, detail in CHECKS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not ok else ""))
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
