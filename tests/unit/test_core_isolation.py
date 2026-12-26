"""Static AST audit verifying M03 dependency isolation and zero solver delegation (D-01)."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[2] / "src" / "numerion"
ALLOWED_LOCAL = {"numerion"}
STDLIB_ONLY_MODULES = {"_validation.py", "exceptions.py", "integration.py", "roots.py"}
NUMPY_ALLOWED_MODULES = {
    "__init__.py",
    "_array_validation.py",
    "analysis.py",
    "interpolation.py",
    "linalg.py",
    "ode.py",
}
FORBIDDEN_THIRD_PARTY = {
    "scipy",
    "mpmath",
    "sympy",
    "matplotlib",
    "pandas",
    "hypothesis",
    "sklearn",
    "torch",
    "jax",
}
FORBIDDEN_NUMPY_ATTRS = {
    "linalg",
    "polynomial",
    "polyfit",
    "polyval",
    "vander",
    "solve",
    "inv",
    "pinv",
    "det",
    "lstsq",
}
FORBIDDEN_ODE_SOLVER_ATTRS = {"solve_ivp", "odeint", "odefun"}


class TestCoreIsolationAST(unittest.TestCase):
    def test_m01_scalar_modules_remain_stdlib_only(self) -> None:
        stdlib = sys.stdlib_module_names
        violations: list[str] = []

        for filename in sorted(STDLIB_ONLY_MODULES):
            path = SRC_DIR / filename
            self.assertTrue(path.exists(), f"Missing M01 module: {filename}")
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in stdlib and top not in ALLOWED_LOCAL:
                            violations.append(f"{filename}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0 or node.module is None:
                        continue
                    top = node.module.split(".")[0]
                    if top not in stdlib and top not in ALLOWED_LOCAL:
                        violations.append(f"{filename}: from {node.module} import ...")

        self.assertEqual(violations, [], f"M01 stdlib-only violations: {violations}")

    def test_m02_src_allows_only_stdlib_numerion_and_numpy(self) -> None:
        py_files = sorted(SRC_DIR.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 9)

        stdlib = sys.stdlib_module_names
        violations: list[str] = []

        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in FORBIDDEN_THIRD_PARTY or (
                            top not in stdlib and top not in ALLOWED_LOCAL and top != "numpy"
                        ):
                            violations.append(f"{path.name}: import {alias.name}")
                        if alias.name.startswith("numpy.linalg") or alias.name.startswith(
                            "numpy.polynomial"
                        ):
                            violations.append(f"{path.name}: forbidden import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0 or node.module is None:
                        continue
                    top = node.module.split(".")[0]
                    if top in FORBIDDEN_THIRD_PARTY or (
                        top not in stdlib and top not in ALLOWED_LOCAL and top != "numpy"
                    ):
                        violations.append(f"{path.name}: from {node.module} import ...")
                    if node.module.startswith("numpy.linalg") or node.module.startswith(
                        "numpy.polynomial"
                    ):
                        violations.append(f"{path.name}: forbidden from {node.module}")

        self.assertEqual(violations, [], f"Forbidden imports detected: {violations}")

    def test_no_prohibited_numpy_solver_delegation(self) -> None:
        violations: list[str] = []
        for path in sorted(SRC_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NUMPY_ATTRS:
                    if isinstance(node.value, ast.Name) and node.value.id in {"np", "numpy"}:
                        violations.append(f"{path.name}: {node.value.id}.{node.attr}")
        self.assertEqual(violations, [], f"Prohibited solver delegation detected: {violations}")

    def test_no_prohibited_external_ode_solver_calls(self) -> None:
        violations: list[str] = []
        for path in sorted(SRC_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ODE_SOLVER_ATTRS:
                    violations.append(f"{path.name}: .{node.attr}")
                elif isinstance(node, ast.Name) and node.id in FORBIDDEN_ODE_SOLVER_ATTRS:
                    violations.append(f"{path.name}: {node.id}")
        self.assertEqual(violations, [], f"Prohibited ODE delegation detected: {violations}")

    def test_m03_scope_includes_ode_and_excludes_unauthorized_modules(self) -> None:
        module_names = {p.stem for p in SRC_DIR.glob("*.py")}
        expected = {
            "__init__",
            "_array_validation",
            "_validation",
            "analysis",
            "exceptions",
            "integration",
            "interpolation",
            "linalg",
            "ode",
            "roots",
        }
        self.assertEqual(module_names, expected)


if __name__ == "__main__":
    unittest.main()
