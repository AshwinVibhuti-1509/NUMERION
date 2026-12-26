"""M04 public API preservation, frozen computational core, and packaging tests."""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

import numerion

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "src" / "numerion"

FROZEN_M03_R2_HASHES: dict[str, str] = {
    "_array_validation.py": "cb3d111595283106ef5a450b68be603f79607adc0c35126a09b634bc5f9bfcd8",
    "_validation.py": "cc97b476c9e9f4bc3b7186e71ed7d45c8ed142cecbbab7babe02bef3fe4e7b17",
    "analysis.py": "8dbe58d87bb0e15f39737f67e69fb26221f6f0d93e6bfe4e514df1c70fdc22a4",
    "exceptions.py": "0006d60d47a88e75bc152832fb74a542b8a2271cd3fe7d6e35de585532c9d1dd",
    "integration.py": "b601f151b7aca31bdf564d09bb072d9c35d78faa1fb39435b2268fc41c966704",
    "interpolation.py": "06ff2b9c486e84b2b367f2213f8ba9c4961dc52622e4296d9e306a4f423505dd",
    "linalg.py": "2d7e3170611c3a6d7b4a28cc50b10d7b4522fcd2ad47ce893e78cf81880b83b4",
    "ode.py": "cbed2512fe63a766dc6e8eb33c77757d0e6421a0b5572a5f895694d4c9672dac",
    "py.typed": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "roots.py": "f6a99aa3784fbc11c4561d13243eb40701c58431e64f00ed90fc740303fddb0a",
}


class TestM04ApiAndFreeze(unittest.TestCase):
    """Verify M04 preserves M03-R2 computational core and exact public signatures."""

    def test_version_and_public_export_count(self) -> None:
        self.assertEqual(numerion.__version__, "0.5.0.dev0")
        self.assertEqual(len(numerion.__all__), 34)

    def test_ten_computational_files_byte_identical_to_m03_r2(self) -> None:
        for fname, expected_sha in FROZEN_M03_R2_HASHES.items():
            path = PKG_DIR / fname
            self.assertTrue(path.is_file(), f"Missing frozen package file: {fname}")
            actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, f"Frozen file modified: {fname}")

    def test_root_and_quadrature_exact_signatures(self) -> None:
        sig_bis = inspect.signature(numerion.bisect)
        self.assertIsNone(sig_bis.parameters["ftol"].default)
        self.assertEqual(sig_bis.parameters["max_iter"].default, 100)

        sig_new = inspect.signature(numerion.newton)
        self.assertIsNone(sig_new.parameters["ftol"].default)
        self.assertEqual(sig_new.parameters["max_iter"].default, 50)
        self.assertNotIn("deriv_tol", sig_new.parameters)

        sig_sec = inspect.signature(numerion.secant)
        self.assertIsNone(sig_sec.parameters["ftol"].default)
        self.assertEqual(sig_sec.parameters["max_iter"].default, 50)
        self.assertNotIn("denom_tol", sig_sec.parameters)

        for fn in (numerion.trapezoidal, numerion.simpson):
            sig_q = inspect.signature(fn)
            self.assertEqual(sig_q.parameters["max_subintervals"].default, 10_000_000)

    def test_pyproject_metadata_and_optional_groups(self) -> None:
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        proj = data["project"]
        self.assertEqual(proj["version"], "0.5.0.dev0")
        self.assertEqual(proj["requires-python"], ">=3.12")
        self.assertEqual(proj["dependencies"], ["numpy>=2.1,<3.0"])
        opt = proj["optional-dependencies"]
        for grp in ("dev", "verify", "edu"):
            self.assertIn(grp, opt)
        edu_pkgs = " ".join(opt["edu"])
        for req in ("matplotlib", "jupyterlab", "ipykernel", "nbformat", "nbclient"):
            self.assertIn(req, edu_pkgs)

    def test_importing_numerion_does_not_load_optional_packages(self) -> None:
        code = (
            "import sys, numerion, json; "
            "forbidden = ['matplotlib', 'nbformat', 'nbclient', 'jupyterlab', "
            "'ipykernel', 'scipy', 'mpmath', 'pytest', 'hypothesis']; "
            "loaded = [m for m in forbidden if m in sys.modules]; "
            "print(json.dumps(loaded))"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(res.stdout), [])


if __name__ == "__main__":
    unittest.main()
