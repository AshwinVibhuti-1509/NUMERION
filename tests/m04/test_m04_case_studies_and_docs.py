"""M04 applied case studies, notebook source inventory, and documentation audit tests."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NB_DIR = REPO_ROOT / "experiments" / "m04" / "notebooks"

EXPECTED_NOTEBOOKS: tuple[tuple[str, str], ...] = (
    ("nb00_welcome", "00_welcome.ipynb"),
    ("nb01_root_finding", "01_root_finding.ipynb"),
    ("nb02_numerical_integration", "02_numerical_integration.ipynb"),
    ("nb03_linear_algebra", "03_linear_algebra.ipynb"),
    ("nb04_interpolation", "04_interpolation.ipynb"),
    ("nb05_differential_equations", "05_differential_equations.ipynb"),
    ("nb06_numerical_stability", "06_numerical_stability.ipynb"),
    ("nb07_rc_circuit", "07_rc_circuit.ipynb"),
    ("nb08_sensor_calibration", "08_sensor_calibration.ipynb"),
    ("nb09_thermal_network", "09_thermal_network.ipynb"),
)


def _load_script(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestM04CaseStudiesAndDocs(unittest.TestCase):
    """Verify applied case studies, clean notebook sources, and doc audit."""

    def test_three_applied_case_studies(self) -> None:
        for script_name in (
            "case_study_rc_circuit.py",
            "case_study_sensor_calibration.py",
            "case_study_thermal_network.py",
        ):
            mod = _load_script(REPO_ROOT / "examples" / script_name)
            summary = mod.run_case_study()
            self.assertIsInstance(summary, dict)
            self.assertIn("case_study", summary)

    def test_api_and_documentation_audit_script_passes(self) -> None:
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "audit_api_documentation.py")],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"Audit failed:\n{res.stdout}\n{res.stderr}")
        self.assertIn("API & Doc Audit PASS", res.stdout)

    def test_notebook_source_inventory_and_clean_policy(self) -> None:
        actual_files = sorted(p.name for p in NB_DIR.glob("*.ipynb"))
        expected_files = [fn for _, fn in EXPECTED_NOTEBOOKS]
        self.assertEqual(actual_files, expected_files)

        for exp_id, fn in EXPECTED_NOTEBOOKS:
            data = json.loads((NB_DIR / fn).read_text(encoding="utf-8"))
            self.assertEqual(data.get("nbformat"), 4)
            studio = data.get("metadata", {}).get("numerion_studio", {})
            self.assertEqual(studio.get("notebook_id"), exp_id)
            for cell in data.get("cells", []):
                src = "".join(cell.get("source", []))
                self.assertNotIn("!pip", src)
                self.assertNotIn("%pip", src)
                self.assertNotIn("C:\\Users\\", src)
                self.assertNotIn("/working_dir/", src)
                if cell.get("cell_type") == "code":
                    self.assertEqual(cell.get("outputs"), [], f"Stale outputs in {fn}")
                    self.assertIsNone(cell.get("execution_count"))


if __name__ == "__main__":
    unittest.main()
