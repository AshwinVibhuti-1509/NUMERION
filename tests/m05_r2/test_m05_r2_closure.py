"""NUMERION-M05-R2 Closure Tests: Counterexamples A-E & isolated status mutant detector."""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np

from numerion.linalg import backward_substitute, forward_substitute, lu_factor

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_tool(name: str):
    p = REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_r2_{name}", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestM05R2Closure:
    def test_counterexample_a_empty_full_profile_rejected(self) -> None:
        vr = _load_tool("verify_release")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty_full.json"
            p.write_text(json.dumps({"profile": "full", "stages": []}), encoding="utf-8")
            errs = vr.validate_stage_evidence_json(p, expected_profile="full")
            assert errs

    def test_counterexample_b_bare_empty_json_nb_rejected(self) -> None:
        vr = _load_tool("verify_release")
        with tempfile.TemporaryDirectory() as td:
            rep = vr._make_valid_nb_report(Path(td), "r1")
            Path(rep["notebooks"][0]["executed_path"]).write_text("{}", encoding="utf-8")
            assert vr.validate_notebook_report(rep, expected_run_id="r1")

    def test_counterexample_c_tampered_nb_artifact_rejected(self) -> None:
        vr = _load_tool("verify_release")
        with tempfile.TemporaryDirectory() as td:
            rep = vr._make_valid_nb_report(Path(td), "r1")
            Path(rep["notebooks"][0]["executed_path"]).write_text("tampered", encoding="utf-8")
            assert vr.validate_notebook_report(rep, expected_run_id="r1")

    def test_counterexample_d_overall_status_fail_rejected(self) -> None:
        vr = _load_tool("verify_release")
        with tempfile.TemporaryDirectory() as td:
            rep = vr._make_valid_nb_report(Path(td), "r1")
            rep["overall_status"] = "FAIL"
            assert vr.validate_notebook_report(rep, expected_run_id="r1")

    def test_counterexample_e_canonical_notebook_inventory(self) -> None:
        vr = _load_tool("verify_release")
        vn = _load_tool("verify_notebooks")
        assert vr.MANDATORY_NOTEBOOKS == vn.MANDATORY_INVENTORY
        fnames = [fn for _, fn in vr.MANDATORY_NOTEBOOKS]
        assert "04_interpolation.ipynb" in fnames
        assert "05_differential_equations.ipynb" in fnames
        assert "06_numerical_stability.ipynb" in fnames

    def test_isolated_fail_status_with_zero_exit_rejected(self) -> None:
        vr = _load_tool("verify_release")
        errs = vr.validate_stage_records(
            [{"stage_id": "S01", "run_id": "current", "status": "FAIL", "exit_code": 0}],
            ["S01"],
            expected_run_id="current",
        )
        assert any("non-PASS status" in e for e in errs), errs

    def test_verify_release_uses_correct_api_doc_auditor(self) -> None:
        txt = (REPO_ROOT / "tools" / "verify_release.py").read_text(encoding="utf-8")
        assert "tools/audit_api_documentation.py" in txt
        assert "tools/audit_api_docs.py" not in txt

    def test_standalone_triangular_substitution_sanity(self) -> None:
        A = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
        b = np.array([1.0, 2.0, 3.0])
        fac = lu_factor(A)
        y = forward_substitute(fac.L, b[fac.pivots])
        x = backward_substitute(fac.U, y)
        assert np.allclose(A @ x, b, rtol=0.0, atol=1e-13)
