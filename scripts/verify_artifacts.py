"""Reproducibility audit for the code-only CerealBench repository.

Verifies the shipped input data, the pinned GPU reference sources, the GPU
runner scripts, and the released GPU reference package. Generated experiment
outputs (results/, figures/) are rebuilt by scripts/run_all.py and the
analysis scripts. The final Statistical Analysis project report PDF and source
ZIP are shipped under docs/assets/; legacy manuscript archives are absent.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

failures = []


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" ({detail})" if detail and not condition else ""))
    if not condition:
        failures.append(name)


def main() -> int:
    # Data.
    data = ROOT / "data" / "cereal.csv"
    check("data file present", data.exists() and data.stat().st_size > 0)
    if data.exists():
        check("data SHA-256 matches pinned checksum", sha256(data) == "2f876afb0c1ab8949c0d2c9191ea7309fdcfdb333415fef7b987626c223fef7f", sha256(data))
    for rel in ("data/README.md", "requirements.txt", "pyproject.toml"):
        check(f"reproducibility input present: {rel}", (ROOT / rel).exists())

    # GPU reference files pinned.
    gpu_ref = ROOT / "gpu" / "o_means_ref"
    expected_gpu = {
        "o_means.py": "32579141523d15655cade49f319ae8122cf2223a60190e5fc19308f737c8421f",
        "schedule.py": "0f784b99f4ce7112fb4c9f2e4bcf5364c831dc677e4672d26b280598a76e21c2",
        "triton_kernels.py": "56965e8a3a7477700b34d7df479aba6ee50638a8bc69ecc46846d75d361b7c94",
        "triton_two_level.py": "1769d19a45328a58b9677003da3945c16fdc9d8f88de4aec8c5c9a305f110836",
    }
    check("GPU reference sources vendored with pinned hashes", all((gpu_ref / n).exists() and sha256(gpu_ref / n) == h for n, h in expected_gpu.items()))
    check("GPU runner scripts present", all((ROOT / "scripts" / n).exists() for n in ("gpu_check.py", "run_gpu_omeans.py", "run_gpu_emeans.py", "_gpu_common.py", "validate_omeans.py")))
    check("GPU setup and run helpers present", all((ROOT / "gpu" / n).exists() for n in ("setup_gpu_env.sh", "run_all_gpu.sh", "requirements-gpu.txt", "requirements-py310.txt", "RUN_GPU_SERVER.md", "REFERENCE.md")))

    # Released GPU reference package (code, rows, verification note).
    gpu_zip = ROOT / "docs" / "assets" / "CerealBench_GPU.zip"
    check("GPU reference package present", gpu_zip.exists() and gpu_zip.stat().st_size > 0)
    if gpu_zip.exists():
        with zipfile.ZipFile(gpu_zip) as z:
            names = set(z.namelist())
            needed = {"CerealBench/scripts/run_gpu_omeans.py", "CerealBench/results/gpu_omeans/omeans_gpu_runs.csv", "CerealBench/notes/gpu_verification.md"}
            check("GPU package contains code, rows, and note", needed <= names, str(sorted(needed - names)))
            check("GPU package integrity", z.testzip() is None)

    # Final project report is shipped; legacy manuscript archives are not.
    for rel in ("artifacts", "docs/assets/CerealBench.pdf", "docs/assets/CerealBench_ICML2027.zip"):
        check(f"legacy report artifact absent: {rel}", not (ROOT / rel).exists())
    for rel in ("docs/assets/CerealBench_DUT_Report_v9.pdf", "docs/assets/CerealBench_DUT_Report_v9.zip"):
        check(f"final project report asset present: {rel}", (ROOT / rel).exists() and (ROOT / rel).stat().st_size > 0)

    print(f"Reproducibility audit: {len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
