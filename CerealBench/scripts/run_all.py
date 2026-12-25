"""Run the full CerealBench pipeline from raw data to tables/figures.

Usage (from the project root, with the pinned virtual environment):
    .venv/Scripts/python.exe scripts/run_all.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(name: str, *args: str) -> None:
    cmd = [sys.executable, str(SCRIPTS / name), *args]
    print(f"\n>>> {' '.join(cmd[1:])}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"<<< {name} completed in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-repeats", type=int, default=120)
    args = parser.parse_args()
    run("run_main.py", "--seeds", "100", "--impute", "median")
    run("run_linkage.py")
    run("make_hierarchical_plots.py")
    run("run_subsample.py", "--subsamples", "100")
    run("run_missing_sensitivity.py", "--seeds", "50")
    run("run_schedule_ablation.py", "--seeds", "100")
    run("run_epoch_budget.py", "--seeds", "30")
    run("run_k_sensitivity.py", "--seeds", "30")
    run("validate_omeans.py")
    run("run_runtime.py", "--repeats", str(args.runtime_repeats), "--warmup", "8")
    run("analyze_results.py")
    run("make_figures.py")
    run("make_tables.py")
    print("\nPipeline complete. Main artifacts: results/, figures/, paper/tables/, paper/figures/.")


if __name__ == "__main__":
    main()
