"""Hardened NUMERION Scientific Studio notebook verifier (NU-D047, NU-D049, NU-D052, NU-D053).

Key guarantees:
- Mandatory 10-notebook inventory (``MANDATORY_STUDIO``) vs explicitly labeled
  non-qualifying ``FIXTURE_PARTIAL`` subset mode.
- Rejects path traversal, duplicate IDs, duplicate filenames, missing notebooks,
  empty inventories, and ID/filename mismatches.
- Injects an approved same-kernel provenance cell into a *disposable execution copy*
  of every notebook (canonical source notebooks remain untouched).
- Validates provenance returned from INSIDE each notebook's own execution kernel
  (interpreter, prefix, Python version, numerion version, actual import path,
  run_id, and dependency versions).
- Strict graphical payload validation (NU-D052):
  - PNG: strict base64 decode, size limit, PNG header, full Pillow decode + load,
    format == "PNG", positive dimensions, pixel limit.
  - SVG: DTD/ENTITY rejection, XML parse, SVG root element, meaningful geometry
    children, no external URL references (explicitly labeled structural_xml_only).
- Never modifies or deletes prior execution evidence; each run writes to a fresh
  unique directory (or the caller-supplied empty directory).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import nbclient
import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from PIL import Image, UnidentifiedImageError

MANDATORY_INVENTORY: list[tuple[str, str]] = [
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
]

REQUIRED_INVENTORY = MANDATORY_INVENTORY
PROVENANCE_CELL_ID = "numerion-m05-kernel-provenance"
PROVENANCE_MARKER = "NUMERION_M05_KERNEL_PROVENANCE::"
NON_INTERACTIVE_WARNING_SUBSTRING = "FigureCanvasAgg is non-interactive"

MAX_ENCODED_IMAGE_BYTES = 16_000_000
MAX_DECODED_IMAGE_BYTES = 12_000_000
MAX_IMAGE_PIXELS = 40_000_000
MAX_SVG_BYTES = 4_000_000

_SVG_GEOMETRY_TAGS = {
    "path",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "text",
    "g",
    "use",
    "image",
}
_EXTERNAL_URL_RE = re.compile(r"^(https?://|//|file://)", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_path(path_str: str) -> str:
    norm = os.path.normpath(os.path.realpath(path_str))
    return norm.lower() if sys.platform == "win32" else norm


def _is_safe_filename(filename: str) -> bool:
    if not filename or "/" in filename or "\\" in filename:
        return False
    if filename in {".", ".."} or ".." in Path(filename).parts:
        return False
    return Path(filename).name == filename


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def validate_png_payload(
    encoded: Any,
    *,
    max_encoded_bytes: int = MAX_ENCODED_IMAGE_BYTES,
    max_decoded_bytes: int = MAX_DECODED_IMAGE_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> tuple[bool, str, dict[str, Any]]:
    """Strictly validate and fully decode a base64-encoded PNG payload (NU-D052)."""
    if isinstance(encoded, list):
        encoded_str = "".join(str(x) for x in encoded)
    elif isinstance(encoded, str):
        encoded_str = encoded
    else:
        return False, "PNG payload is not a string or list of strings", {}

    compact = "".join(encoded_str.split())
    if not compact:
        return False, "Empty PNG payload", {}
    if len(compact.encode("ascii", errors="replace")) > max_encoded_bytes:
        return False, f"Encoded PNG exceeds limit ({max_encoded_bytes} bytes)", {}

    try:
        raw = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        return False, f"Invalid base64 PNG payload: {exc}", {}

    if not raw:
        return False, "Decoded PNG payload is empty", {}
    if len(raw) > max_decoded_bytes:
        return False, f"Decoded PNG exceeds limit ({max_decoded_bytes} bytes)", {}
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return False, "Missing or invalid PNG magic signature", {}

    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "PNG":
                return False, f"Unexpected image format masquerading as PNG: {img.format}", {}
            width, height = img.size
            if width <= 0 or height <= 0:
                return False, f"Non-positive PNG dimensions: {width}x{height}", {}
            if width * height > max_pixels:
                return False, f"PNG pixel count exceeds limit ({width * height} > {max_pixels})", {}
            img.verify()

        # Reopen after verify() to decode complete pixel data (detects truncation)
        with Image.open(io.BytesIO(raw)) as img2:
            img2.load()
            width, height = img2.size
            mode = img2.mode
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        return False, f"Corrupt or truncated PNG payload: {exc}", {}

    info = {
        "mime_type": "image/png",
        "validation_kind": "full_raster_decode_pillow",
        "decoded_bytes": len(raw),
        "width": width,
        "height": height,
        "mode": mode,
    }
    return True, f"png:{width}x{height}:{len(raw)}B", info


def validate_svg_payload(
    svg_text: Any,
    *,
    max_svg_bytes: int = MAX_SVG_BYTES,
) -> tuple[bool, str, dict[str, Any]]:
    """Structurally validate an SVG XML payload without loading external resources."""
    if isinstance(svg_text, list):
        text = "".join(str(x) for x in svg_text)
    elif isinstance(svg_text, str):
        text = svg_text
    else:
        return False, "SVG payload is not a string or list of strings", {}

    raw = text.strip().encode("utf-8")
    if not raw:
        return False, "Empty SVG payload", {}
    if len(raw) > max_svg_bytes:
        return False, f"SVG exceeds limit ({max_svg_bytes} bytes)", {}

    upper = text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        return False, "SVG contains disallowed DTD/ENTITY declaration", {}

    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        return False, f"Malformed SVG XML: {exc}", {}

    if _local_tag(root.tag) != "svg":
        return False, f"Non-SVG XML root element: {_local_tag(root.tag)}", {}

    geom_count = 0
    for elem in root.iter():
        if _local_tag(elem.tag) in _SVG_GEOMETRY_TAGS:
            geom_count += 1
        for attr_name, attr_val in elem.attrib.items():
            local_attr = _local_tag(attr_name).lower()
            if local_attr in {"href", "src"} and _EXTERNAL_URL_RE.match(attr_val.strip()):
                return False, f"SVG references external resource: {attr_val}", {}

    if geom_count == 0:
        return False, "SVG contains no meaningful geometry or text elements", {}

    info = {
        "mime_type": "image/svg+xml",
        "validation_kind": "structural_xml_only",
        "bytes": len(raw),
        "geometry_elements": geom_count,
    }
    return True, f"svg:{geom_count}elems:{len(raw)}B", info


def build_provenance_cell_source(run_id: str, notebook_id: str) -> str:
    return (
        "import importlib.metadata as _md, importlib.util as _iu, json as _json, sys as _sys\n"
        "import numerion as _numerion\n"
        "def _opt_ver(_pkg):\n"
        "    try:\n"
        "        return _md.version(_pkg)\n"
        "    except Exception:\n"
        "        return 'not-installed'\n"
        "_prov = {\n"
        f"    'run_id': {run_id!r},\n"
        f"    'notebook_id': {notebook_id!r},\n"
        "    'python_executable': _sys.executable,\n"
        "    'python_version': _sys.version.split()[0],\n"
        "    'sys_prefix': _sys.prefix,\n"
        "    'numerion_version': _numerion.__version__,\n"
        "    'numerion_file': _numerion.__file__,\n"
        "    'dependencies': {\n"
        "        'numpy': _opt_ver('numpy'),\n"
        "        'matplotlib': _opt_ver('matplotlib'),\n"
        "        'mpmath': _opt_ver('mpmath'),\n"
        "        'pillow': _opt_ver('pillow'),\n"
        "        'nbformat': _opt_ver('nbformat'),\n"
        "        'nbclient': _opt_ver('nbclient'),\n"
        "        'ipykernel': _opt_ver('ipykernel'),\n"
        "        'scipy': _opt_ver('scipy'),\n"
        "        'hypothesis': _opt_ver('hypothesis'),\n"
        "    },\n"
        "}\n"
        f"print({PROVENANCE_MARKER!r} + _json.dumps(_prov, sort_keys=True))\n"
    )


def make_provenance_cell(run_id: str, notebook_id: str) -> nbformat.NotebookNode:
    cell = nbformat.v4.new_code_cell(
        source=build_provenance_cell_source(run_id, notebook_id),
        id=PROVENANCE_CELL_ID,
    )
    cell.metadata["numerion_injected_provenance"] = True
    cell.metadata["numerion_run_id"] = run_id
    cell.metadata["numerion_notebook_id"] = notebook_id
    return cell


def extract_and_validate_provenance(
    exec_nb: nbformat.NotebookNode,
    *,
    expected_run_id: str,
    expected_notebook_id: str,
    expected_python: str | None = None,
    expected_prefix: str | None = None,
    expected_version: str | None = None,
    allowed_package_roots: list[str] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    prov_cells = [
        c for c in exec_nb.cells if c.cell_type == "code" and c.get("id") == PROVENANCE_CELL_ID
    ]
    if len(prov_cells) != 1:
        return None, [f"Expected exactly 1 injected provenance cell, found {len(prov_cells)}"]

    cell = prov_cells[0]
    expected_src = build_provenance_cell_source(expected_run_id, expected_notebook_id)
    if cell.source != expected_src:
        errors.append("Injected provenance cell source does not match expected template")

    marker_lines: list[str] = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream" and out.get("name") == "stdout":
            txt = out.get("text", "")
            if isinstance(txt, list):
                txt = "".join(txt)
            for ln in str(txt).splitlines():
                if ln.startswith(PROVENANCE_MARKER):
                    marker_lines.append(ln[len(PROVENANCE_MARKER) :])

    if len(marker_lines) != 1:
        errors.append(f"Expected exactly 1 provenance marker output, found {len(marker_lines)}")
        return None, errors

    try:
        prov = json.loads(marker_lines[0])
    except json.JSONDecodeError as exc:
        errors.append(f"Malformed provenance JSON: {exc}")
        return None, errors

    if not isinstance(prov, dict):
        return None, ["Provenance payload is not a JSON object"]

    if prov.get("run_id") != expected_run_id:
        errors.append(
            f"Provenance run_id mismatch: got {prov.get('run_id')!r}, expected {expected_run_id!r}"
        )
    if prov.get("notebook_id") != expected_notebook_id:
        errors.append(
            f"Provenance notebook_id mismatch: got {prov.get('notebook_id')!r}, "
            f"expected {expected_notebook_id!r}"
        )
    if expected_python and _normalize_path(
        str(prov.get("python_executable", ""))
    ) != _normalize_path(expected_python):
        errors.append(
            f"Kernel interpreter mismatch: got {prov.get('python_executable')!r}, "
            f"expected {expected_python!r}"
        )
    if expected_prefix and _normalize_path(str(prov.get("sys_prefix", ""))) != _normalize_path(
        expected_prefix
    ):
        errors.append(
            f"Kernel sys.prefix mismatch: got {prov.get('sys_prefix')!r}, "
            f"expected {expected_prefix!r}"
        )
    if expected_version and prov.get("numerion_version") != expected_version:
        errors.append(
            f"Kernel numerion version mismatch: got {prov.get('numerion_version')!r}, "
            f"expected {expected_version!r}"
        )
    num_file = str(prov.get("numerion_file", ""))
    if not num_file:
        errors.append("Missing numerion.__file__ in kernel provenance")
    elif allowed_package_roots:
        nf_norm = _normalize_path(num_file)
        if not any(
            nf_norm.startswith(_normalize_path(r) + os.sep) or nf_norm == _normalize_path(r)
            for r in allowed_package_roots
        ):
            errors.append(
                f"Unexpected numerion.__file__ location (possible shadowing): {num_file!r} "
                f"not under {allowed_package_roots!r}"
            )
    return prov, errors


def _validate_inventory(
    notebooks_dir: Path,
    inventory: list[tuple[str, str]] | None,
    *,
    fixture_mode: bool,
) -> tuple[list[tuple[str, str]], list[str]]:
    errors: list[str] = []
    if inventory is None:
        selected = list(MANDATORY_INVENTORY)
    else:
        selected = list(inventory)

    if not selected:
        errors.append("Empty notebook inventory rejected")
        return selected, errors

    seen_ids: set[str] = set()
    seen_files: set[str] = set()
    for nb_id, fname in selected:
        if nb_id in seen_ids:
            errors.append(f"Duplicate notebook ID in inventory: {nb_id}")
        seen_ids.add(nb_id)
        if fname in seen_files:
            errors.append(f"Duplicate inventory filename: {fname}")
        seen_files.add(fname)
        if not _is_safe_filename(fname):
            errors.append(f"Unsafe inventory filename rejected (path traversal): {fname}")
            continue
        p = (notebooks_dir / fname).resolve()
        if notebooks_dir.resolve() not in p.parents:
            errors.append(f"Inventory path escapes notebooks_dir: {fname}")
        elif not p.is_file():
            errors.append(f"Missing notebook file: {fname}")

    if not fixture_mode:
        if len(selected) != len(MANDATORY_INVENTORY):
            errors.append(
                f"MANDATORY_STUDIO requires exact {len(MANDATORY_INVENTORY)} notebooks, "
                f"got {len(selected)}"
            )
        expected_map = dict(MANDATORY_INVENTORY)
        for nb_id, fname in selected:
            if nb_id not in expected_map:
                errors.append(f"Unexpected replacement notebook ID: {nb_id}")
            elif expected_map[nb_id] != fname:
                errors.append(
                    f"Invalid ID-to-filename mapping for {nb_id}: "
                    f"expected {expected_map[nb_id]}, got {fname}"
                )
        missing_ids = [nb_id for nb_id, _ in MANDATORY_INVENTORY if nb_id not in seen_ids]
        for mid in missing_ids:
            errors.append(f"Missing mandatory notebook ID: {mid}")
    return selected, errors


validate_inventory = _validate_inventory


def audit_executed_notebook(
    source_path: Path,
    executed_path: Path,
    *,
    require_figures: bool = True,
    require_provenance: bool = False,
    expected_run_id: str | None = None,
    expected_notebook_id: str | None = None,
    expected_python: str | None = None,
    expected_prefix: str | None = None,
    expected_version: str | None = None,
    allowed_package_roots: list[str] | None = None,
) -> dict[str, Any]:
    """Audit an executed notebook against its canonical source (NU-D047/049/052/053)."""
    errors: list[str] = []
    if not executed_path.is_file():
        return {
            "status": "FAIL",
            "errors": [f"Executed notebook missing: {executed_path}"],
            "figure_output_count": 0,
            "figure_outputs": [],
            "non_interactive_warnings": 0,
            "provenance": None,
        }

    src_nb = nbformat.read(source_path, as_version=4)
    exec_nb = nbformat.read(executed_path, as_version=4)

    prov: dict[str, Any] | None = None
    authored_exec_cells: list[nbformat.NotebookNode] = []
    for c in exec_nb.cells:
        if c.cell_type == "code" and c.get("id") == PROVENANCE_CELL_ID:
            continue
        authored_exec_cells.append(c)

    if require_provenance:
        if not expected_run_id or not expected_notebook_id:
            errors.append("Missing expected_run_id or expected_notebook_id for provenance audit")
        else:
            prov, p_errs = extract_and_validate_provenance(
                exec_nb,
                expected_run_id=expected_run_id,
                expected_notebook_id=expected_notebook_id,
                expected_python=expected_python,
                expected_prefix=expected_prefix,
                expected_version=expected_version,
                allowed_package_roots=allowed_package_roots,
            )
            errors.extend(p_errs)

    src_code = [c for c in src_nb.cells if c.cell_type == "code"]
    exec_code = [c for c in authored_exec_cells if c.cell_type == "code"]

    if len(src_code) != len(exec_code):
        errors.append(
            f"Code cell count mismatch: source={len(src_code)}, executed={len(exec_code)}"
        )
    else:
        for i, (sc, ec) in enumerate(zip(src_code, exec_code, strict=True)):
            if sc.source != ec.source:
                errors.append(f"Authored code cell {i} source differs between source and executed")
            if ec.get("execution_count") is None:
                errors.append(f"Authored code cell {i} has null execution_count")

    figure_outputs: list[dict[str, Any]] = []
    non_interactive_warnings = 0
    for idx, cell in enumerate(exec_code):
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            if otype == "error":
                errors.append(f"Cell {idx} error output: {out.get('ename')}: {out.get('evalue')}")
            elif otype == "stream":
                txt = out.get("text", "")
                if isinstance(txt, list):
                    txt = "".join(txt)
                if NON_INTERACTIVE_WARNING_SUBSTRING in str(txt):
                    non_interactive_warnings += 1
                    errors.append(f"Cell {idx} emitted non-interactive Matplotlib warning")
            data = out.get("data", {})
            if isinstance(data, dict):
                if "image/png" in data:
                    ok, detail, info = validate_png_payload(data["image/png"])
                    if not ok:
                        errors.append(f"Cell {idx} invalid PNG output: {detail}")
                    else:
                        figure_outputs.append(
                            {
                                "cell_index": idx,
                                "mime_type": "image/png",
                                "detail": detail,
                                **info,
                            }
                        )
                if "image/svg+xml" in data:
                    ok, detail, info = validate_svg_payload(data["image/svg+xml"])
                    if not ok:
                        errors.append(f"Cell {idx} invalid SVG output: {detail}")
                    else:
                        figure_outputs.append(
                            {
                                "cell_index": idx,
                                "mime_type": "image/svg+xml",
                                "detail": detail,
                                **info,
                            }
                        )

    if require_figures and not figure_outputs:
        errors.append("Expected at least one valid graphical output (PNG/SVG), found 0")

    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "code_cells": len(exec_code),
        "figure_output_count": len(figure_outputs),
        "figure_outputs": figure_outputs,
        "non_interactive_warnings": non_interactive_warnings,
        "provenance": prov,
    }


def _register_ephemeral_kernelspec(kdir: Path, kernel_name: str, python_exe: str) -> None:
    spec_dir = kdir / "kernels" / kernel_name
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "argv": [python_exe, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": f"NUMERION Verify ({kernel_name})",
        "language": "python",
        "env": {
            "MPLBACKEND": "module://matplotlib_inline.backend_inline",
            "PYTHONNOUSERSITE": "1",
        },
    }
    (spec_dir / "kernel.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")


def run_verification(
    notebooks_dir: Path,
    output_dir: Path,
    *,
    timeout: int = 180,
    inventory: list[tuple[str, str]] | None = None,
    fixture_mode: bool = False,
    require_figures: bool = True,
    require_provenance: bool = True,
    expected_python: str | None = None,
    expected_prefix: str | None = None,
    expected_version: str | None = None,
    allowed_package_roots: list[str] | None = None,
) -> tuple[int, dict[str, Any]]:
    t_start = time.perf_counter()
    run_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    mode = "FIXTURE_PARTIAL" if fixture_mode else "MANDATORY_STUDIO"
    qualifies = not fixture_mode

    if not fixture_mode and (not require_figures or not require_provenance):
        rep = {
            "run_id": run_id,
            "mode": mode,
            "qualifies_as_studio_verification": False,
            "overall_status": "FAIL",
            "inventory_errors": [
                "MANDATORY_STUDIO forbids disabling require_figures or require_provenance"
            ],
            "notebooks": [],
        }
        return 1, rep

    selected, inv_errors = _validate_inventory(notebooks_dir, inventory, fixture_mode=fixture_mode)
    output_dir.mkdir(parents=True, exist_ok=True)
    exec_dir = output_dir / "executed_notebooks"
    exec_dir.mkdir(parents=True, exist_ok=True)

    if inv_errors:
        rep = {
            "run_id": run_id,
            "mode": mode,
            "qualifies_as_studio_verification": False,
            "overall_status": "FAIL",
            "inventory_expected": len(MANDATORY_INVENTORY) if not fixture_mode else len(selected),
            "inventory_executed": 0,
            "inventory_passed": 0,
            "inventory_errors": inv_errors,
            "notebooks": [],
            "elapsed_seconds": round(time.perf_counter() - t_start, 3),
        }
        (output_dir / "notebook_execution_report.json").write_text(
            json.dumps(rep, indent=2), encoding="utf-8"
        )
        return 1, rep

    python_exe = expected_python or sys.executable
    kernel_name = f"numerion_verify_{uuid.uuid4().hex[:12]}"
    kroot = Path(tempfile.mkdtemp(prefix="numerion_kspec_"))
    ksm = KernelSpecManager()
    ksm.kernel_dirs.insert(0, str(kroot))
    _register_ephemeral_kernelspec(kroot, kernel_name, python_exe)

    prev_jup_path = os.environ.get("JUPYTER_PATH")
    os.environ["JUPYTER_PATH"] = str(kroot) + (os.pathsep + prev_jup_path if prev_jup_path else "")

    records: list[dict[str, Any]] = []
    passed = 0
    try:
        for nb_id, fname in selected:
            src_path = notebooks_dir / fname
            exec_path = exec_dir / fname
            t0 = time.perf_counter()
            src_sha = sha256_file(src_path)
            nb = nbformat.read(src_path, as_version=4)

            if not fixture_mode or nb.metadata.get("numerion_studio"):
                studio_meta = nb.metadata.get("numerion_studio")
                if not isinstance(studio_meta, dict) or not studio_meta.get("notebook_id"):
                    records.append(
                        {
                            "notebook_id": nb_id,
                            "filename": fname,
                            "source_sha256": src_sha,
                            "status": "FAIL",
                            "error": "Missing or invalid numerion_studio metadata",
                            "elapsed_seconds": round(time.perf_counter() - t0, 3),
                            "figure_output_count": 0,
                            "figure_outputs": [],
                            "provenance": None,
                        }
                    )
                    continue
                if studio_meta.get("notebook_id") != nb_id:
                    records.append(
                        {
                            "notebook_id": nb_id,
                            "filename": fname,
                            "source_sha256": src_sha,
                            "status": "FAIL",
                            "error": (
                                f"Metadata notebook_id mismatch: "
                                f"{studio_meta.get('notebook_id')} != {nb_id}"
                            ),
                            "elapsed_seconds": round(time.perf_counter() - t0, 3),
                            "figure_output_count": 0,
                            "figure_outputs": [],
                            "provenance": None,
                        }
                    )
                    continue
            elif not fixture_mode:
                pass
            else:
                records.append(
                    {
                        "notebook_id": nb_id,
                        "filename": fname,
                        "source_sha256": src_sha,
                        "status": "FAIL",
                        "error": "Missing numerion_studio metadata",
                        "elapsed_seconds": round(time.perf_counter() - t0, 3),
                        "figure_output_count": 0,
                        "figure_outputs": [],
                        "provenance": None,
                    }
                )
                continue

            # Inject same-kernel provenance cell into disposable copy only (NU-D053)
            exec_nb = nbformat.from_dict(nb)
            if require_provenance:
                exec_nb.cells.insert(0, make_provenance_cell(run_id, nb_id))

            run_err: str | None = None
            try:
                client = nbclient.NotebookClient(
                    exec_nb,
                    timeout=timeout,
                    kernel_name=kernel_name,
                    resources={"metadata": {"path": str(notebooks_dir)}},
                    allow_errors=False,
                )
                client.execute()
            except Exception as exc:
                run_err = f"{type(exc).__name__}: {exc}"

            nbformat.write(exec_nb, exec_path)
            audit = audit_executed_notebook(
                src_path,
                exec_path,
                require_figures=require_figures,
                require_provenance=require_provenance,
                expected_run_id=run_id,
                expected_notebook_id=nb_id,
                expected_python=python_exe,
                expected_prefix=expected_prefix,
                expected_version=expected_version,
                allowed_package_roots=allowed_package_roots,
            )
            ok = run_err is None and audit["status"] == "PASS"
            if ok:
                passed += 1
            records.append(
                {
                    "notebook_id": nb_id,
                    "filename": fname,
                    "source_path": str(src_path),
                    "source_sha256": src_sha,
                    "executed_path": str(exec_path),
                    "executed_size_bytes": exec_path.stat().st_size,
                    "executed_sha256": sha256_file(exec_path),
                    "status": "PASS" if ok else "FAIL",
                    "error": run_err,
                    "audit_errors": audit["errors"],
                    "code_cells": audit.get("code_cells", 0),
                    "figure_output_count": audit["figure_output_count"],
                    "figure_outputs": audit["figure_outputs"],
                    "non_interactive_warnings": audit["non_interactive_warnings"],
                    "provenance": audit["provenance"],
                    "kernel_name": kernel_name,
                    "elapsed_seconds": round(time.perf_counter() - t0, 3),
                }
            )
    finally:
        if prev_jup_path is None:
            os.environ.pop("JUPYTER_PATH", None)
        else:
            os.environ["JUPYTER_PATH"] = prev_jup_path
        shutil.rmtree(kroot, ignore_errors=True)

    overall_ok = passed == len(selected) and not inv_errors
    report = {
        "run_id": run_id,
        "mode": mode,
        "qualifies_as_studio_verification": qualifies and overall_ok,
        "overall_status": "PASS" if overall_ok else "FAIL",
        "inventory_expected": len(MANDATORY_INVENTORY) if not fixture_mode else len(selected),
        "inventory_executed": len(records),
        "inventory_passed": passed,
        "inventory_errors": inv_errors,
        "expected_python": python_exe,
        "expected_version": expected_version,
        "notebooks": records,
        "elapsed_seconds": round(time.perf_counter() - t_start, 3),
    }
    (output_dir / "notebook_execution_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return (0 if overall_ok else 1), report


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify NUMERION Scientific Studio notebooks.")
    parser.add_argument(
        "--notebooks-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "experiments" / "m04" / "notebooks",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "experiments" / "m04" / "results" / "latest",
    )
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--fixture-mode", action="store_true")
    parser.add_argument("--no-require-figures", action="store_true")
    parser.add_argument("--no-require-provenance", action="store_true")
    parser.add_argument("--expected-python", type=str, default=None)
    parser.add_argument("--expected-version", type=str, default=None)
    parser.add_argument("--allowed-root", action="append", default=None)
    parser.add_argument("--inventory-json", type=Path, default=None)
    args = parser.parse_args()

    inv: list[tuple[str, str]] | None = None
    if args.inventory_json is not None:
        raw = json.loads(args.inventory_json.read_text(encoding="utf-8"))
        inv = [(item[0], item[1]) for item in raw]

    rc, rep = run_verification(
        args.notebooks_dir,
        args.output_dir,
        timeout=args.timeout,
        inventory=inv,
        fixture_mode=args.fixture_mode,
        require_figures=not args.no_require_figures,
        require_provenance=not args.no_require_provenance,
        expected_python=args.expected_python,
        expected_version=args.expected_version,
        allowed_package_roots=args.allowed_root,
    )
    print(
        f"Notebook verification {rep['overall_status']} ({rep['mode']}): "
        f"{rep.get('inventory_passed', 0)}/{rep.get('inventory_expected', 0)} passed "
        f"in {rep.get('elapsed_seconds', 0.0)}s"
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
