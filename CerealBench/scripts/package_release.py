"""Build a clean, self-contained release archive of CerealBench.

Excludes the local virtual environment, TeX installation, caches, LaTeX
intermediates, preview images, and nested Git metadata. Includes the paper
PDF, LaTeX source, generated tables/figures, raw and derived results, tests,
code, notes, vendored reference sources, and the original objective.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "CerealBench_release.zip"

EXCLUDED_DIR_NAMES = {".venv", "tools", "__pycache__", ".git", "preview", "_preview", "CerealBench_release"}
EXCLUDED_FILE_NAMES = {
    "CerealBench_release.zip",
    "main.aux",
    "main.log",
    "main.out",
    "main.blg",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def included(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIR_NAMES or part.startswith("CerealBench_release") for part in rel.parts[:-1]):
        return False
    if path.name in EXCLUDED_FILE_NAMES or path.name.startswith("CerealBench_release"):
        return False
    if path.suffix in EXCLUDED_SUFFIXES:
        return False
    return True


def main() -> None:
    if OUT.exists():
        OUT.unlink()
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p))
    with zipfile.ZipFile(OUT, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in files:
            zf.write(path, arcname=str(Path("CerealBench") / path.relative_to(ROOT)))
    size_mb = OUT.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT.name}: {len(files)} files, {size_mb:.2f} MB")
    tops = sorted({str(Path("CerealBench") / p.relative_to(ROOT).parts[0]) if len(p.relative_to(ROOT).parts) > 1 else p.name for p in files})
    print("Top-level entries:", ", ".join(tops))


if __name__ == "__main__":
    main()
