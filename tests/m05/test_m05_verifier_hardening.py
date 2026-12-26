"""M05 verification hardening tests: NU-D052 (Pillow PNG/SVG), NU-D053 (provenance), NU-D054."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import nbformat
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_tool(name: str):
    path = REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_valid_png_b64(size: tuple[int, int] = (16, 16), fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=(30, 100, 180))
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_valid_svg() -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50">'
        '<rect x="5" y="5" width="90" height="40" fill="#1e64b4"/>'
        "</svg>"
    )


def _make_executed_nb_with_prov(
    run_id: str,
    nb_id: str,
    prov_override: dict | None = None,
    *,
    code_src: str = "x = 1",
    png_b64: str | None = None,
    include_prov_cell: bool = True,
    prov_marker_raw: str | None = None,
    mod=None,
) -> tuple[nbformat.NotebookNode, nbformat.NotebookNode]:
    src = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(code_src)])
    exec_cells = []
    if include_prov_cell:
        pcell = mod.make_provenance_cell(run_id, nb_id)
        if prov_marker_raw is not None:
            pcell.outputs = [nbformat.v4.new_output("stream", name="stdout", text=prov_marker_raw)]
        else:
            prov = {
                "run_id": run_id,
                "notebook_id": nb_id,
                "python_executable": sys.executable,
                "python_version": sys.version.split()[0],
                "sys_prefix": sys.prefix,
                "numerion_version": "0.5.0.dev0",
                "numerion_file": str(REPO_ROOT / "src" / "numerion" / "__init__.py"),
                "dependencies": {"numpy": "2.5.5"},
            }
            if prov_override:
                prov.update(prov_override)
            pcell.outputs = [
                nbformat.v4.new_output(
                    "stream",
                    name="stdout",
                    text=mod.PROVENANCE_MARKER + json.dumps(prov, sort_keys=True) + "\n",
                )
            ]
        exec_cells.append(pcell)

    outputs = []
    if png_b64 is not None:
        outputs.append(nbformat.v4.new_output("display_data", data={"image/png": png_b64}))
    exec_cells.append(nbformat.v4.new_code_cell(code_src, execution_count=1, outputs=outputs))
    exc = nbformat.v4.new_notebook(cells=exec_cells)
    return src, exc


class TestNUD052GraphicalPayloadValidation(unittest.TestCase):
    """All 11+ mandatory NU-D052 PNG and SVG validation tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.vnb = _load_tool("verify_notebooks")

    def test_valid_generated_png(self) -> None:
        ok, detail, info = self.vnb.validate_png_payload(_make_valid_png_b64())
        self.assertTrue(ok, detail)
        self.assertEqual(info["width"], 16)
        self.assertEqual(info["validation_kind"], "full_raster_decode_pillow")

    def test_signature_only_corrupt_png_rejected(self) -> None:
        # Exact supervisor counterexample from NU-D052
        corrupt = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode("ascii")
        ok, detail, _ = self.vnb.validate_png_payload(corrupt)
        self.assertFalse(ok)
        self.assertIn("Corrupt", detail)

    def test_truncated_png_rejected(self) -> None:
        valid = base64.b64decode(_make_valid_png_b64((64, 64)))
        truncated = base64.b64encode(valid[: len(valid) // 2]).decode("ascii")
        ok, _, _ = self.vnb.validate_png_payload(truncated)
        self.assertFalse(ok)

    def test_invalid_base64_rejected(self) -> None:
        ok, detail, _ = self.vnb.validate_png_payload("%%%NOT_BASE64%%%")
        self.assertFalse(ok)
        self.assertIn("base64", detail.lower())

    def test_jpeg_masquerading_as_png_rejected(self) -> None:
        jpeg_b64 = _make_valid_png_b64((16, 16), fmt="JPEG")
        ok, _, _ = self.vnb.validate_png_payload(jpeg_b64)
        self.assertFalse(ok)

    def test_empty_graphical_payload_rejected(self) -> None:
        ok_p, _, _ = self.vnb.validate_png_payload("")
        ok_s, _, _ = self.vnb.validate_svg_payload("   ")
        self.assertFalse(ok_p)
        self.assertFalse(ok_s)

    def test_excessive_resource_limit_rejected(self) -> None:
        ok, detail, _ = self.vnb.validate_png_payload(_make_valid_png_b64((64, 64)), max_pixels=100)
        self.assertFalse(ok)
        self.assertIn("pixel", detail.lower())

    def test_valid_svg_structural(self) -> None:
        ok, detail, info = self.vnb.validate_svg_payload(_make_valid_svg())
        self.assertTrue(ok, detail)
        self.assertEqual(info["validation_kind"], "structural_xml_only")

    def test_malformed_svg_rejected(self) -> None:
        ok, _, _ = self.vnb.validate_svg_payload("<svg><rect></svg>")
        self.assertFalse(ok)

    def test_non_svg_xml_root_rejected(self) -> None:
        ok, detail, _ = self.vnb.validate_svg_payload("<html><body>hi</body></html>")
        self.assertFalse(ok)
        self.assertIn("root", detail.lower())

    def test_svg_external_url_and_dtd_rejected(self) -> None:
        ext_svg = '<svg xmlns="http://www.w3.org/2000/svg"><image href="https://example.com/a.png"/></svg>'
        ok1, _, _ = self.vnb.validate_svg_payload(ext_svg)
        self.assertFalse(ok1)
        dtd_svg = (
            '<!DOCTYPE svg [<!ENTITY x "y">]><svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>'
        )
        ok2, _, _ = self.vnb.validate_svg_payload(dtd_svg)
        self.assertFalse(ok2)

    def test_missing_graphical_output_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "src.ipynb"
            exc_p = Path(td) / "exc.ipynb"
            src, exc = _make_executed_nb_with_prov("r1", "nb_test", png_b64=None, mod=self.vnb)
            nbformat.write(src, src_p)
            nbformat.write(exc, exc_p)
            res = self.vnb.audit_executed_notebook(
                src_p,
                exc_p,
                require_figures=True,
                require_provenance=True,
                expected_run_id="r1",
                expected_notebook_id="nb_test",
                expected_python=sys.executable,
                expected_prefix=sys.prefix,
                expected_version="0.5.0.dev0",
                allowed_package_roots=[str(REPO_ROOT / "src")],
            )
            self.assertEqual(res["status"], "FAIL")
            self.assertTrue(any("graphical output" in e.lower() for e in res["errors"]))


class TestNUD053SameKernelProvenance(unittest.TestCase):
    """All mandatory NU-D053 same-kernel provenance negative tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.vnb = _load_tool("verify_notebooks")
        cls.png = _make_valid_png_b64()

    def _audit(self, src, exc, **kw):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "s.ipynb"
            ep = Path(td) / "e.ipynb"
            nbformat.write(src, sp)
            nbformat.write(exc, ep)
            defaults = dict(
                require_figures=True,
                require_provenance=True,
                expected_run_id="run_ok",
                expected_notebook_id="nb00_welcome",
                expected_python=sys.executable,
                expected_prefix=sys.prefix,
                expected_version="0.5.0.dev0",
                allowed_package_roots=[str(REPO_ROOT / "src")],
            )
            defaults.update(kw)
            return self.vnb.audit_executed_notebook(sp, ep, **defaults)

    def test_valid_same_kernel_provenance_passes(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok", "nb00_welcome", png_b64=self.png, mod=self.vnb
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "PASS", res["errors"])

    def test_wrong_kernel_interpreter_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok",
            "nb00_welcome",
            {"python_executable": "/wrong/python"},
            png_b64=self.png,
            mod=self.vnb,
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")

    def test_wrong_numerion_version_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok",
            "nb00_welcome",
            {"numerion_version": "0.4.0.dev0"},
            png_b64=self.png,
            mod=self.vnb,
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")

    def test_shadowed_package_location_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok",
            "nb00_welcome",
            {"numerion_file": "/evil/shadow/numerion/__init__.py"},
            png_b64=self.png,
            mod=self.vnb,
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")

    def test_missing_provenance_cell_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok", "nb00_welcome", include_prov_cell=False, png_b64=self.png, mod=self.vnb
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")

    def test_missing_provenance_marker_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok", "nb00_welcome", prov_marker_raw="no marker\n", png_b64=self.png, mod=self.vnb
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")

    def test_malformed_provenance_json_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok",
            "nb00_welcome",
            prov_marker_raw=self.vnb.PROVENANCE_MARKER + "{bad json\n",
            png_b64=self.png,
            mod=self.vnb,
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")

    def test_mismatched_run_id_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok",
            "nb00_welcome",
            {"run_id": "stale_old_run"},
            png_b64=self.png,
            mod=self.vnb,
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")

    def test_altered_scientific_cell_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok", "nb00_welcome", code_src="x = 1", png_b64=self.png, mod=self.vnb
        )
        exc.cells[-1].source = "x = 999  # altered after execution"
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")

    def test_wrong_sys_prefix_rejected(self) -> None:
        src, exc = _make_executed_nb_with_prov(
            "run_ok",
            "nb00_welcome",
            {"sys_prefix": "/other/venv"},
            png_b64=self.png,
            mod=self.vnb,
        )
        res = self._audit(src, exc)
        self.assertEqual(res["status"], "FAIL")


class TestNUD054VerifierSelfTests(unittest.TestCase):
    def test_all_15_fail_closed_self_tests_pass(self) -> None:
        vr = _load_tool("verify_release")
        rc, payload = vr.run_fail_closed_self_tests()
        self.assertEqual(rc, 0, payload)
        self.assertGreaterEqual(payload["passed_checks"], 15)
        self.assertEqual(payload["passed_checks"], payload["total_checks"])


if __name__ == "__main__":
    unittest.main()
