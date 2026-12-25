"""Report whether this machine can run the optional GPU reference scripts."""

from __future__ import annotations

from _common import ROOT  # noqa: F401  (sets import paths)

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()
    from _gpu_common import preflight

    try:
        info = preflight(require_triton=True)
    except SystemExit as exc:
        if args.json:
            print(json.dumps({"ready": False, "exit_code": int(exc.code)}))
        return int(exc.code)
    if args.json:
        print(json.dumps({"ready": True, **info}, indent=2))
    else:
        print("GPU stack is ready for the reference scripts:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        print("\nNext: python scripts/run_gpu_omeans.py --seeds 0 1 2")
        print("      python scripts/run_gpu_emeans.py --seeds 0 1 2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
