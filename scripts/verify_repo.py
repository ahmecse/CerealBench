"""Repository audit for the CerealBench GitHub repository.

Checks the industry-standard layout, README and website links, released archives,
data integrity, and the pinned GPU reference.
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
    # README links and hygiene.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for token in ("docs/assets/CerealBench.pdf", "artifacts/CerealBench_ICML2027.zip", "docs/assets/CerealBench_GPU.zip", "artifacts/CerealBench.bib"):
        check(f"README references {token}", token in readme)
    check("README has no pending wording", "pending" not in readme.lower())
    check("README has no em dash", "\u2014" not in readme)

    # Website.
    html_path = ROOT / "docs" / "index.html"
    html = html_path.read_text(encoding="utf-8") if html_path.exists() else ""
    check("website exists", html_path.exists() and "CerealBench" in html)
    check("website references paper, LaTeX ZIP, GPU package and BibTeX", all(x in html for x in ("assets/CerealBench.pdf", "assets/CerealBench_ICML2027.zip", "assets/CerealBench_GPU.zip", "assets/CerealBench.bib")))
    check("website has no pending wording or em dash", "pending" not in html.lower() and "\u2014" not in html)
    check("website references both hierarchy figures", "fig_ward_dendrogram.png" in html and "fig_linkage_dendrograms.png" in html)
    check("website assets exist", all((ROOT / "docs" / "assets" / n).exists() for n in ("CerealBench.pdf", "CerealBench_ICML2027.zip", "CerealBench_GPU.zip", "CerealBench.bib", "fig_ward_dendrogram.png", "fig_linkage_dendrograms.png")))

    # Source, data, tests and project meta.
    for rel in (
        "data/cereal.csv",
        "src/cerealbench/__init__.py",
        "scripts/run_all.py",
        "scripts/verify_repo.py",
        "gpu/run_all_gpu.sh",
        "gpu/README.md",
        "tests/test_data_metrics.py",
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
        "artifacts/README.md",
        "data/README.md",
    ):
        check(f"required file exists: {rel}", (ROOT / rel).exists())

    data = ROOT / "data" / "cereal.csv"
    if data.exists():
        check("data SHA-256 matches paper", sha(data) == "2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f")

    # Layout: package at repo root, no old nested project or stale build outputs.
    for rel in ("CerealBench", "results", "figures", "notes", "vendor", "paper"):
        check(f"removed/absent from repository root: {rel}", not (ROOT / rel).exists())

    # GPU reference pinned.
    gpu_ref = ROOT / "gpu" / "o_means_ref"
    expected_gpu = {
        "o_means.py": "32579141523d15655cade49f319ae8122cf2223a60190e5fc19308f737c8421f",
        "schedule.py": "0f784b99f4ce7112fb4c9f2e4bcf5364c831dc677e4672d26b280598a76e21c2",
        "triton_kernels.py": "56965e8a3a7477700b34d7df479aba6ee50638a8bc69ecc46846d75d361b7c94",
        "triton_two_level.py": "1769d19a45328a58b9677003da3945c16fdc9d8f88de4aec8c5c9a305f110836",
    }
    check("GPU reference files present with pinned hashes", all((gpu_ref / n).exists() and sha(gpu_ref / n) == h for n, h in expected_gpu.items()))

    # LaTeX artifact.
    latex_zip = ROOT / "artifacts" / "CerealBench_ICML2027.zip"
    check("LaTeX ZIP exists in artifacts/", latex_zip.exists())
    if latex_zip.exists():
        with zipfile.ZipFile(latex_zip) as z:
            names = set(z.namelist())
            needed = {"main.tex", "icml2027.sty", "icml2027.bst", "references.bib", "main.pdf", "figures/fig_ward_dendrogram.pdf", "figures/fig_linkage_dendrograms.pdf", "tables/tab_gpu.tex"}
            check("LaTeX ZIP contains the full ICML 2027 project", needed <= names, str(sorted(needed - names)))
            main_tex = z.read("main.tex").decode("utf-8", "ignore")
            check("LaTeX main.tex uses icml2027 style and has no appendix", "icml2027" in main_tex and "\\appendix" not in main_tex)
            check("LaTeX main.tex keeps the GPU table and both hierarchy figures in the main body", "tab_gpu" in main_tex and "fig_ward_dendrogram" in main_tex and "fig_linkage_dendrograms" in main_tex)
            check("LaTeX ZIP integrity", z.testzip() is None)

    # GPU package in website assets.
    gpu_zip = ROOT / "docs" / "assets" / "CerealBench_GPU.zip"
    check("GPU package exists", gpu_zip.exists())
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
