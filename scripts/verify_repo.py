"""Repository audit for the final CerealBench project repository.

Checks the code, documentation and reproducibility layout, the project page,
data integrity, the pinned GPU reference, and the final Statistical Analysis
project report assets. Legacy manuscript archives are intentionally absent.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" ({detail})" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    # README: code, reproduction, and the final Statistical Analysis project report.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for token in ("docs/assets/CerealBench_GPU.zip", "docs/assets/CerealBench_DUT_Report_v9.pdf", "docs/assets/CerealBench_DUT_Report_v9.zip", "data/cereal.csv", "scripts/run_all.py", "tests/", "pyproject.toml", "Project Page", "Statistical Analysis Project"):
        check(f"README references {token}", token in readme)
    for banned in ("CerealBench_ICML2027", "CerealBench.pdf", "CerealBench.bib", "artifacts/", "Paper PDF", "BibTeX", "ICML", "manuscript", "paper", "pending"):
        check(f"README contains no {banned!r}", banned.lower() not in readme.lower())

    # Project page: code, results, red palette, and the final project report.
    html_path = ROOT / "docs" / "index.html"
    html = html_path.read_text(encoding="utf-8") if html_path.exists() else ""
    title = "CerealBench: An Empirical Comparison of k-means, e-means, o-means, and Hierarchical Clustering on Small Tabular Data"
    short = "CerealBench: k-means vs. e-means, o-means, and Hierarchical Clustering"
    check("project page exists with final full title", html_path.exists() and title in html)
    check("project page highlights the recommended short name", short in html)
    check("README uses the final full title and short-name highlight", title in readme and short in readme)
    for token in ("https://github.com/ahmecse/CerealBench", "assets/CerealBench_GPU.zip", "assets/CerealBench_DUT_Report_v9.pdf", "Project report (PDF)", "blob/main/data/cereal.csv", "abstract.html", "assets/CerealBench.bib", "assets/fig_quality.png", "assets/fig_stability_schedule.png", "assets/fig_ward_dendrogram.png", "assets/fig_linkage_dendrograms.png", "Key References", "Citation"):
        check(f"project page references {token}", token in html)
    for banned in ("assets/CerealBench.pdf", "assets/CerealBench_ICML2027.zip", "Paper PDF", "LaTeX ZIP", "ICML", "Format Preprint", "Acceptance is not claimed", "\u2014", "pending"):
        check(f"project page contains no {banned!r}", banned.lower() not in html.lower())
    check("project page has no script.js dependency", 'src="script.js"' not in html and not (ROOT / "docs" / "script.js").exists())
    css = (ROOT / "docs" / "styles.css").read_text(encoding="utf-8") if (ROOT / "docs" / "styles.css").exists() else ""
    check("project page uses the cardinal red palette", "#8C1D40" in css)
    check("project page has no old navy accent", "#1b4f78" not in css.lower() and "#173f62" not in css.lower())
    check("project page assets exist", all((ROOT / "docs" / "assets" / n).exists() for n in ("CerealBench_GPU.zip", "CerealBench.bib", "CerealBench_Abstract.pdf", "CerealBench_DUT_Report_v9.pdf", "CerealBench_DUT_Report_v9.zip", "fig_quality.png", "fig_stability_schedule.png", "fig_ward_dendrogram.png", "fig_linkage_dendrograms.png")))
    abstract_path = ROOT / "docs" / "abstract.html"
    abstract = abstract_path.read_text(encoding="utf-8") if abstract_path.exists() else ""
    check("single-page abstract exists with full title and short name", abstract_path.exists() and title in abstract and short in abstract and "Key References" in abstract and abstract.count("<li>") == 5)
    check("abstract page links GitHub, data, BibTeX, abstract PDF and project report", all(x in abstract for x in ("https://github.com/ahmecse/CerealBench", "blob/main/data/cereal.csv", "assets/CerealBench.bib", "assets/CerealBench_Abstract.pdf", "assets/CerealBench_DUT_Report_v9.pdf")))
    for banned in ("CerealBench.pdf", "CerealBench_ICML2027.zip"):
        check(f"report asset absent from docs/assets: {banned}", not (ROOT / "docs" / "assets" / banned).exists())

    # Source, data, tests and project metadata.
    for rel in (
        "data/cereal.csv",
        "data/README.md",
        "src/cerealbench/__init__.py",
        "src/cerealbench/data.py",
        "src/cerealbench/metrics.py",
        "src/cerealbench/methods.py",
        "src/cerealbench/omeans_cpu.py",
        "scripts/run_all.py",
        "scripts/verify_repo.py",
        "scripts/verify_artifacts.py",
        "gpu/run_all_gpu.sh",
        "gpu/README.md",
        "tests/test_data_metrics.py",
        "tests/test_methods.py",
        "tests/test_omeans_cpu.py",
        "tests/test_hierarchy_gpu.py",
        "requirements.txt",
        "pyproject.toml",
        "LICENSE",
        "README.md",
        "CITATION.cff",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "CODE_OF_CONDUCT.md",
        "SECURITY.md",
        ".editorconfig",
        "Makefile",
        ".github/workflows/ci.yml",
        ".github/pull_request_template.md",
        ".github/ISSUE_TEMPLATE/bug_report.md",
        ".github/ISSUE_TEMPLATE/feature_request.md",
        "docs/README.md",
        "docs/abstract.html",
        "docs/assets/CerealBench.bib",
        "docs/assets/CerealBench_Abstract.pdf",
        "docs/assets/CerealBench_DUT_Report_v9.pdf",
        "docs/assets/CerealBench_DUT_Report_v9.zip",
    ):
        check(f"required file exists: {rel}", (ROOT / rel).exists())

    # Legacy report archives and stale working paths must not be shipped.
    for rel in ("artifacts", "CerealBench", "CerealBench_ICML2027", "CerealBench_DUT_Report", "results", "figures", "notes", "vendor", "paper"):
        check(f"legacy report/stale path absent: {rel}", not (ROOT / rel).exists())

    data = ROOT / "data" / "cereal.csv"
    if data.exists():
        check("data SHA-256 matches pinned checksum", sha(data) == "2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f")

    # GPU reference pinned.
    gpu_ref = ROOT / "gpu" / "o_means_ref"
    expected_gpu = {
        "o_means.py": "32579141523d15655cade49f319ae8122cf2223a60190e5fc19308f737c8421f",
        "schedule.py": "0f784b99f4ce7112fb4c9f2e4bcf5364c831dc677e4672d26b280598a76e21c2",
        "triton_kernels.py": "56965e8a3a7477700b34d7df479aba6ee50638a8bc69ecc46846d75d361b7c94",
        "triton_two_level.py": "1769d19a45328a58b9677003da3945c16fdc9d8f88de4aec8c5c9a305f110836",
    }
    check("GPU reference files present with pinned hashes", all((gpu_ref / n).exists() and sha(gpu_ref / n) == h for n, h in expected_gpu.items()))

    # GPU reference package in website assets.
    gpu_zip = ROOT / "docs" / "assets" / "CerealBench_GPU.zip"
    check("GPU reference package exists", gpu_zip.exists())
    if gpu_zip.exists():
        with zipfile.ZipFile(gpu_zip) as z:
            names = set(z.namelist())
            needed = {"CerealBench/scripts/run_gpu_omeans.py", "CerealBench/results/gpu_omeans/omeans_gpu_runs.csv", "CerealBench/notes/gpu_verification.md"}
            check("GPU package contains code, rows, and verification note", needed <= names, str(sorted(needed - names)))
            check("GPU package integrity", z.testzip() is None)

    print(f"Repository audit: {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
