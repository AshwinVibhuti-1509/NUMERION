"""NUMERION-M04-R1 targeted regression tests for NU-D047, NU-D048, and NU-D049."""

from __future__ import annotations

import base64
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_tool_module(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


AUDIT_MOD = _load_tool_module("m04_r1_audit_docs", "tools/audit_api_documentation.py")
VERIFY_NB_MOD = _load_tool_module("m04_r1_verify_nb", "tools/verify_notebooks.py")


class TestM04R1ApiDocAuditorMutations(unittest.TestCase):
    """Verify AST-based API doc auditor catches all 8 meaningful documentation discrepancies."""

    def setUp(self) -> None:
        self.inv = AUDIT_MOD.build_api_inventory()
        self.base_text = (REPO_ROOT / "docs" / "API_REFERENCE.md").read_text(encoding="utf-8")

    def _audit_mutated(self, mutated: str) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "API_REFERENCE.md"
            p.write_text(mutated, encoding="utf-8")
            return AUDIT_MOD.audit_api_reference(p, self.inv)

    def test_baseline_passes_cleanly(self) -> None:
        self.assertEqual(self._audit_mutated(self.base_text), [])

    def test_newton_max_iter_999_detected(self) -> None:
        old = (
            "def newton(\n    f: Callable[[float], float],\n"
            "    df: Callable[[float], float],\n    x0: float,\n    *,\n"
            "    atol: float = 1e-12,\n    rtol: float = 1e-12,\n"
            "    ftol: float | None = None,\n    max_iter: int = 50,"
        )
        new = old.replace("max_iter: int = 50,", "max_iter: int = 999,")
        self.assertIn(old, self.base_text)
        errs = self._audit_mutated(self.base_text.replace(old, new, 1))
        self.assertTrue(any("newton" in e and "max_iter" in e for e in errs), errs)

    def test_bisect_wrong_tolerance_detected(self) -> None:
        old = (
            "def bisect(\n    f: Callable[[float], float],\n"
            "    a: float,\n    b: float,\n    *,\n    atol: float = 1e-12,"
        )
        new = old.replace("atol: float = 1e-12,", "atol: float = 1e-9,")
        self.assertIn(old, self.base_text)
        errs = self._audit_mutated(self.base_text.replace(old, new, 1))
        self.assertTrue(any("bisect" in e and "atol" in e for e in errs), errs)

    def test_simpson_wrong_max_subintervals_detected(self) -> None:
        old = (
            "def simpson(\n    f: Callable[[float], float],\n"
            "    a: float,\n    b: float,\n    n: int,\n    *,\n"
            "    max_subintervals: int = 10_000_000,"
        )
        new = old.replace("10_000_000", "500")
        self.assertIn(old, self.base_text)
        errs = self._audit_mutated(self.base_text.replace(old, new, 1))
        self.assertTrue(any("simpson" in e and "max_subintervals" in e for e in errs), errs)

    def test_unsupported_keyword_argument_detected(self) -> None:
        old = "def lu_factor(A: Any, *, singular_tol: float = 0.0) -> LUFactorization"
        new = (
            "def lu_factor(A: Any, *, singular_tol: float = 0.0, "
            "extra_kw: int = 0) -> LUFactorization"
        )
        self.assertIn(old, self.base_text)
        errs = self._audit_mutated(self.base_text.replace(old, new, 1))
        self.assertTrue(any("lu_factor" in e for e in errs), errs)

    def test_missing_parameter_detected(self) -> None:
        old = "def backward_substitute(U: Any, b: Any) -> np.ndarray"
        new = "def backward_substitute(U: Any) -> np.ndarray"
        self.assertIn(old, self.base_text)
        errs = self._audit_mutated(self.base_text.replace(old, new, 1))
        self.assertTrue(any("backward_substitute" in e for e in errs), errs)

    def test_wrong_keyword_only_designation_detected(self) -> None:
        old = "def lu_factor(A: Any, *, singular_tol: float = 0.0) -> LUFactorization"
        new = "def lu_factor(A: Any, singular_tol: float = 0.0) -> LUFactorization"
        self.assertIn(old, self.base_text)
        errs = self._audit_mutated(self.base_text.replace(old, new, 1))
        self.assertTrue(any("kind mismatch" in e and "lu_factor" in e for e in errs), errs)

    def test_missing_dataclass_field_detected(self) -> None:
        old = "`step_size: float`, `function_evaluations: int`, `bounds: tuple[float, float]`."
        new = "`function_evaluations: int`, `bounds: tuple[float, float]`."
        self.assertIn(old, self.base_text)
        errs = self._audit_mutated(self.base_text.replace(old, new, 1))
        self.assertTrue(any("QuadratureResult" in e and "step_size" in e for e in errs), errs)

    def test_wrong_enum_value_detected(self) -> None:
        old = '- `TOLERANCE_MET = "tolerance_met"`'
        new = '- `TOLERANCE_MET = "wrong_value"`'
        self.assertIn(old, self.base_text)
        errs = self._audit_mutated(self.base_text.replace(old, new, 1))
        self.assertTrue(any("TerminationReason" in e and "TOLERANCE_MET" in e for e in errs), errs)


class TestM04R1NotebookInventoryAndRendering(unittest.TestCase):
    """Verify NU-D047 visualization auditor and NU-D049 strict inventory semantics."""

    def test_empty_inventory_rejected_mandatory_and_fixture(self) -> None:
        nb_dir = REPO_ROOT / "experiments" / "m04" / "notebooks"
        with tempfile.TemporaryDirectory() as td:
            rc_m, rep_m = VERIFY_NB_MOD.run_verification(nb_dir, Path(td) / "m", inventory=[])
            self.assertNotEqual(rc_m, 0)
            self.assertEqual(rep_m["overall_status"], "FAIL")
            self.assertFalse(rep_m["qualifies_as_studio_verification"])

            rc_f, rep_f = VERIFY_NB_MOD.run_verification(
                nb_dir, Path(td) / "f", inventory=[], fixture_mode=True
            )
            self.assertNotEqual(rc_f, 0)
            self.assertEqual(rep_f["mode"], "FIXTURE_PARTIAL")
            self.assertFalse(rep_f["qualifies_as_studio_verification"])

    def test_mandatory_inventory_rejects_subset_replacement_and_mismatch(self) -> None:
        nb_dir = REPO_ROOT / "experiments" / "m04" / "notebooks"
        req = list(VERIFY_NB_MOD.REQUIRED_INVENTORY)

        # Subset (9/10)
        _, errs = VERIFY_NB_MOD.validate_inventory(nb_dir, req[:-1], fixture_mode=False)
        self.assertTrue(errs)

        # Replacement ID
        replaced = req[:-1] + [("nb99_fake", "09_thermal_network.ipynb")]
        _, errs = VERIFY_NB_MOD.validate_inventory(nb_dir, replaced, fixture_mode=False)
        self.assertTrue(any("Unexpected replacement" in e for e in errs), errs)

        # Duplicate filename
        dup_file = req[:-1] + [("nb09_thermal_network", "08_sensor_calibration.ipynb")]
        _, errs = VERIFY_NB_MOD.validate_inventory(nb_dir, dup_file, fixture_mode=False)
        self.assertTrue(any("Duplicate inventory filename" in e for e in errs), errs)

        # Swapped ID-to-filename association
        swapped = list(req)
        swapped[0] = ("nb00_welcome", "01_root_finding.ipynb")
        swapped[1] = ("nb01_root_finding", "00_welcome.ipynb")
        _, errs = VERIFY_NB_MOD.validate_inventory(nb_dir, swapped, fixture_mode=False)
        self.assertTrue(any("Invalid ID-to-filename" in e for e in errs), errs)

    def test_visualization_auditor_rejects_missing_invalid_and_warning_outputs(self) -> None:
        valid_png = (
            "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAE0lE"
            "QVR4nGPkEpFjgAEmOAsvBwAMqABEMm0NowAAAABJRU5ErkJggg=="
        )
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "src.ipynb"
            exec_p = Path(td) / "exec.ipynb"

            src_nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("print('ok')")])
            nbformat.write(src_nb, src_p)

            # 1. Missing graphical output
            e1 = nbformat.v4.new_notebook(
                cells=[
                    nbformat.v4.new_code_cell(
                        "print('ok')",
                        execution_count=1,
                        outputs=[nbformat.v4.new_output("stream", name="stdout", text="ok\n")],
                    )
                ]
            )
            nbformat.write(e1, exec_p)
            a1 = VERIFY_NB_MOD.audit_executed_notebook(
                src_p, exec_p, require_figures=True, require_provenance=False
            )
            self.assertEqual(a1["status"], "FAIL")
            self.assertEqual(a1["figure_output_count"], 0)

            # 2. Invalid PNG header
            bad_png = base64.b64encode(b"NOTAPNG" + b"\x00" * 32).decode("ascii")
            e2 = nbformat.v4.new_notebook(
                cells=[
                    nbformat.v4.new_code_cell(
                        "print('ok')",
                        execution_count=1,
                        outputs=[
                            nbformat.v4.new_output("display_data", data={"image/png": bad_png})
                        ],
                    )
                ]
            )
            nbformat.write(e2, exec_p)
            a2 = VERIFY_NB_MOD.audit_executed_notebook(
                src_p, exec_p, require_figures=True, require_provenance=False
            )
            self.assertEqual(a2["status"], "FAIL")

            # 3. Non-interactive Matplotlib warning
            e3 = nbformat.v4.new_notebook(
                cells=[
                    nbformat.v4.new_code_cell(
                        "print('ok')",
                        execution_count=1,
                        outputs=[
                            nbformat.v4.new_output(
                                "stream",
                                name="stderr",
                                text=(
                                    "UserWarning: FigureCanvasAgg is non-interactive, "
                                    "and thus cannot be shown\n"
                                ),
                            ),
                            nbformat.v4.new_output("display_data", data={"image/png": valid_png}),
                        ],
                    )
                ]
            )
            nbformat.write(e3, exec_p)
            a3 = VERIFY_NB_MOD.audit_executed_notebook(
                src_p, exec_p, require_figures=True, require_provenance=False
            )
            self.assertEqual(a3["status"], "FAIL")
            self.assertEqual(a3["non_interactive_warnings"], 1)

            # 4. Clean valid PNG passes
            e4 = nbformat.v4.new_notebook(
                cells=[
                    nbformat.v4.new_code_cell(
                        "print('ok')",
                        execution_count=1,
                        outputs=[
                            nbformat.v4.new_output("display_data", data={"image/png": valid_png})
                        ],
                    )
                ]
            )
            nbformat.write(e4, exec_p)
            a4 = VERIFY_NB_MOD.audit_executed_notebook(
                src_p, exec_p, require_figures=True, require_provenance=False
            )
            self.assertEqual(a4["status"], "PASS")
            self.assertEqual(a4["figure_output_count"], 1)


if __name__ == "__main__":
    unittest.main()
