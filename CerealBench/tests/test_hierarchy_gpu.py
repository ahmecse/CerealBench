"""Checks for the official GPU reference assets and the FAISS compatibility shim."""

from __future__ import annotations

import hashlib
import py_compile
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class TestGPUReferenceAssets(unittest.TestCase):
    EXPECTED = {
        "o_means.py": "32579141523d15655cade49f319ae8122cf2223a60190e5fc19308f737c8421f",
        "schedule.py": "0f784b99f4ce7112fb4c9f2e4bcf5364c831dc677e4672d26b280598a76e21c2",
        "triton_kernels.py": "56965e8a3a7477700b34d7df479aba6ee50638a8bc69ecc46846d75d361b7c94",
        "triton_two_level.py": "1769d19a45328a58b9677003da3945c16fdc9d8f88de4aec8c5c9a305f110836",
    }

    def test_reference_files_are_present_and_hash_pinned(self) -> None:
        base = ROOT / "gpu" / "o_means_ref"
        for name, digest in self.EXPECTED.items():
            p = base / name
            self.assertTrue(p.exists(), name)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), digest, name)
        self.assertTrue((base / "LICENSE").exists())
        self.assertTrue((base / "__init__.py").exists())
        self.assertTrue((ROOT / "gpu" / "README.md").exists())
        self.assertTrue((ROOT / "gpu" / "requirements-gpu.txt").exists())

    def test_gpu_scripts_compile(self) -> None:
        for rel in [
            "scripts/run_gpu_omeans.py",
            "scripts/run_gpu_emeans.py",
            "scripts/gpu_check.py",
            "scripts/_gpu_common.py",
            "gpu/o_means_ref/o_means.py",
            "gpu/o_means_ref/schedule.py",
            "gpu/o_means_ref/triton_kernels.py",
            "gpu/o_means_ref/triton_two_level.py",
        ]:
            py_compile.compile(str(ROOT / rel), doraise=True)

    def test_gpu_preflight_fails_cleanly_on_cpu_host(self) -> None:
        # This test host has no torch/CUDA. The preflight must not raise an
        # uncaught traceback; it reports a clear message and exits with 2.
        import importlib.util
        import subprocess

        if importlib.util.find_spec("torch") is not None:
            self.skipTest("PyTorch is installed; CPU-only preflight expectation does not apply")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gpu_check.py"), "--json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("GPU stack is not ready", proc.stderr)
        self.assertIn('"ready": false', proc.stdout)

    def test_faiss_split_epsilon_compatibility_shim(self) -> None:
        # FAISS 1.16.1 omits _SPLIT_EPSILON, imported by the pinned o-means
        # reference. The wrapper must restore the pinned value before import.
        import importlib.util

        if importlib.util.find_spec("faiss") is None:
            self.skipTest("faiss is not installed in this environment")
        scripts = str(ROOT / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import faiss.contrib.e_means.base as emeans_base
        import run_gpu_omeans

        run_gpu_omeans._ensure_faiss_split_epsilon()
        self.assertTrue(hasattr(emeans_base, "_SPLIT_EPSILON"))
        self.assertEqual(emeans_base._SPLIT_EPSILON, 1e-4)


if __name__ == "__main__":
    unittest.main()
