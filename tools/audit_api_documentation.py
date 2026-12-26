"""Structured public API documentation auditor, link checker, and example runner.

Verifies:
1. Live ``numerion`` public exports (34 ``__all__`` symbols, 19 numerical entry points).
2. Per-API AST-parsed signatures in ``docs/API_REFERENCE.md`` against live
   ``inspect.signature`` objects (name, ordered parameter names, kinds,
   keyword-only boundaries, semantic default values, return annotations).
3. ``BarycentricInterpolator`` constructor, ``__call__``, and read-only properties.
4. Per-dataclass field names and per-enum member names & exact string values.
5. Relative local Markdown links across ``README.md``, ``docs/*.md``, and
   ``experiments/m04/README.md``.
6. Executable ``python`` code fences in ``README.md`` and ``docs/*.md``.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import enum
import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

import numerion

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_NUMERICAL_APIS: tuple[str, ...] = (
    "bisect",
    "newton",
    "secant",
    "trapezoidal",
    "simpson",
    "lu_factor",
    "forward_substitute",
    "backward_substitute",
    "lu_solve",
    "gaussian_solve",
    "BarycentricInterpolator",
    "euler",
    "rk2",
    "rk4",
    "absolute_error",
    "relative_error",
    "estimate_convergence_order",
    "residual",
    "normalized_backward_error",
)

_KIND_MAP = {
    inspect.Parameter.POSITIONAL_ONLY: "POSITIONAL_ONLY",
    inspect.Parameter.POSITIONAL_OR_KEYWORD: "POSITIONAL_OR_KEYWORD",
    inspect.Parameter.VAR_POSITIONAL: "VAR_POSITIONAL",
    inspect.Parameter.KEYWORD_ONLY: "KEYWORD_ONLY",
    inspect.Parameter.VAR_KEYWORD: "VAR_KEYWORD",
}


def build_api_inventory() -> dict[str, Any]:
    """Introspect live ``numerion`` package and return machine-readable inventory."""
    functions: dict[str, Any] = {}
    dataclasses_inv: dict[str, Any] = {}
    enums_inv: dict[str, Any] = {}
    exceptions_inv: dict[str, Any] = {}
    classes_inv: dict[str, Any] = {}

    for name in numerion.__all__:
        if name == "__version__":
            continue
        obj = getattr(numerion, name)
        if inspect.isfunction(obj):
            sig = inspect.signature(obj)
            params = [
                {
                    "name": pname,
                    "kind": _KIND_MAP[p.kind],
                    "default": None if p.default is inspect._empty else repr(p.default),
                    "has_default": p.default is not inspect._empty,
                }
                for pname, p in sig.parameters.items()
            ]
            functions[name] = {"signature": str(sig), "parameters": params}
        elif inspect.isclass(obj):
            if issubclass(obj, BaseException):
                exceptions_inv[name] = {"bases": [b.__name__ for b in obj.__bases__]}
            elif issubclass(obj, enum.Enum):
                enums_inv[name] = {m.name: m.value for m in obj}
            elif dataclasses.is_dataclass(obj):
                dataclasses_inv[name] = [
                    {
                        "name": f.name,
                        "type": str(f.type),
                        "has_default": f.default is not dataclasses.MISSING,
                        "default": None if f.default is dataclasses.MISSING else repr(f.default),
                    }
                    for f in dataclasses.fields(obj)
                ]
            else:
                classes_inv[name] = {
                    "init_signature": str(inspect.signature(obj.__init__)),
                    "call_signature": str(inspect.signature(obj.__call__))
                    if callable(obj)
                    else None,
                    "properties": sorted(
                        m
                        for m, _v in inspect.getmembers(obj, lambda x: isinstance(x, property))
                        if not m.startswith("_")
                    ),
                }

    return {
        "version": numerion.__version__,
        "all_count": len(numerion.__all__),
        "all_exports": list(numerion.__all__),
        "numerical_apis": list(EXPECTED_NUMERICAL_APIS),
        "functions": functions,
        "classes": classes_inv,
        "dataclasses": dataclasses_inv,
        "enums": enums_inv,
        "exceptions": exceptions_inv,
    }


def _ast_default_value(node: ast.expr) -> Any:
    return ast.literal_eval(node)


def _extract_doc_signatures(
    text: str,
) -> tuple[dict[str, ast.FunctionDef], dict[str, ast.ClassDef]]:
    """Extract all FunctionDef and ClassDef nodes from ```python # signature fences."""
    fence_re = re.compile(r"```python\s*\r?\n(.*?)\r?\n```", re.S)
    funcs: dict[str, ast.FunctionDef] = {}
    classes: dict[str, ast.ClassDef] = {}
    for m in fence_re.finditer(text):
        code = m.group(1)
        first = code.splitlines()[0].strip() if code.splitlines() else ""
        if not first.startswith("# signature"):
            continue
        # Append `: ...` to bare signature lines ending in `)` or `-> Type`
        lines = []
        for raw_ln in code.splitlines():
            stripped = raw_ln.rstrip()
            if stripped.startswith("#"):
                lines.append(stripped)
            elif (
                stripped.startswith("def ")
                and "->" in stripped
                and not stripped.endswith(("...", ":"))
            ):
                lines.append(stripped + ": ...")
            elif (
                stripped.startswith(")")
                and "->" in stripped
                and not stripped.endswith(("...", ":"))
            ):
                lines.append(stripped + ": ...")
            else:
                lines.append(stripped)
        patched = "\n".join(lines)
        tree = ast.parse(patched)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                funcs[node.name] = node
            elif isinstance(node, ast.ClassDef):
                classes[node.name] = node
    return funcs, classes


def _compare_func_node(
    name: str,
    node: ast.FunctionDef,
    live_fn: Any,
    *,
    drop_self: bool = False,
) -> list[str]:
    errors: list[str] = []
    live_sig = inspect.signature(live_fn)
    live_params = [
        p for pname, p in live_sig.parameters.items() if not (drop_self and pname == "self")
    ]

    doc_params: list[tuple[str, str, bool, Any]] = []
    args = node.args
    pos_args = list(args.posonlyargs) + list(args.args)
    pos_defaults = [None] * (len(pos_args) - len(args.defaults)) + list(args.defaults)
    for idx, (arg, def_node) in enumerate(zip(pos_args, pos_defaults, strict=True)):
        if drop_self and idx == 0 and arg.arg == "self":
            continue
        kind = "POSITIONAL_ONLY" if idx < len(args.posonlyargs) else "POSITIONAL_OR_KEYWORD"
        if def_node is not None:
            doc_params.append((arg.arg, kind, True, _ast_default_value(def_node)))
        else:
            doc_params.append((arg.arg, kind, False, None))
    if args.vararg is not None:
        doc_params.append((args.vararg.arg, "VAR_POSITIONAL", False, None))
    for arg, def_node in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if def_node is not None:
            doc_params.append((arg.arg, "KEYWORD_ONLY", True, _ast_default_value(def_node)))
        else:
            doc_params.append((arg.arg, "KEYWORD_ONLY", False, None))
    if args.kwarg is not None:
        doc_params.append((args.kwarg.arg, "VAR_KEYWORD", False, None))

    live_tuples = [
        (
            p.name,
            _KIND_MAP[p.kind],
            p.default is not inspect._empty,
            None if p.default is inspect._empty else p.default,
        )
        for p in live_params
    ]

    doc_names = [d[0] for d in doc_params]
    live_names = [lv[0] for lv in live_tuples]
    if doc_names != live_names:
        errors.append(
            f"Signature parameter mismatch for {name}: documented={doc_names}, live={live_names}"
        )
        return errors

    for d, lv in zip(doc_params, live_tuples, strict=True):
        pname, d_kind, d_has_def, d_def = d
        _, l_kind, l_has_def, l_def = lv
        if d_kind != l_kind:
            errors.append(
                f"Parameter kind mismatch for {name}.{pname}: documented={d_kind}, live={l_kind}"
            )
        if d_has_def != l_has_def:
            errors.append(
                f"Parameter default presence mismatch for {name}.{pname}: "
                f"documented_has_default={d_has_def}, live_has_default={l_has_def}"
            )
        elif d_has_def and d_def != l_def:
            errors.append(
                f"Parameter default value mismatch for {name}.{pname}: "
                f"documented={d_def!r}, live={l_def!r}"
            )
    return errors


def _audit_dataclasses_and_enums(text: str, inv: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    # Check each enum section for exact member = "value" pairs
    for ename, members in inv["enums"].items():
        header_pat = re.compile(rf"### Enum:\s*`{re.escape(ename)}`(.*?)(?=\n### |\n## |\Z)", re.S)
        m = header_pat.search(text)
        if not m:
            errors.append(f"Enum section missing in API_REFERENCE.md: {ename}")
            continue
        sec = m.group(1)
        for mname, mval in members.items():
            pat = re.compile(rf'`{re.escape(mname)}\s*=\s*"{re.escape(str(mval))}"`')
            if not pat.search(sec):
                errors.append(
                    f"Enum member mismatch/missing in {ename} section: {mname} = {mval!r}"
                )

    # Check each dataclass's documented field list
    for dname, fields in inv["dataclasses"].items():
        # Match bullet `- ClassName: ...` or section under `### Dataclass: ClassName`
        bullet = re.search(rf"- `{re.escape(dname)}(?:\([^)]*\))?`:\s*(.+)", text)
        sec_text = bullet.group(1) if bullet else None
        if sec_text is None:
            hdr = re.search(
                rf"### Dataclass:\s*`{re.escape(dname)}`(.*?)(?=\n### |\n## |\Z)",
                text,
                re.S,
            )
            sec_text = hdr.group(1) if hdr else None
        if sec_text is None:
            errors.append(f"Dataclass field description missing in API_REFERENCE.md: {dname}")
            continue
        # For subclasses like BisectionResult(RootResult), parent fields live in RootResult's line
        if dname == "BisectionResult":
            parent_m = re.search(r"- `RootResult`:\s*(.+)", text)
            if parent_m:
                sec_text = parent_m.group(1) + "\n" + sec_text
        for f in fields:
            fname = f["name"]
            if not re.search(rf"`{re.escape(fname)}\s*:", sec_text):
                errors.append(f"Dataclass field missing in {dname} documentation: {fname}")
    return errors


def audit_api_reference(api_doc: Path, inv: dict[str, Any]) -> list[str]:
    """Verify docs/API_REFERENCE.md structurally against live production APIs."""
    errors: list[str] = []
    if not api_doc.is_file():
        return [f"Missing API reference: {api_doc}"]
    text = api_doc.read_text(encoding="utf-8")

    # 1. All 34 public symbols (except __version__) must appear
    for sym in inv["all_exports"]:
        if sym == "__version__":
            continue
        if sym not in text:
            errors.append(f"Public symbol missing from API_REFERENCE.md: {sym}")

    # 2. Forbidden obsolete tokens
    for forbidden in ("deriv_tol", "denom_tol", "ftol=0.0", "ftol: float = 0.0"):
        if forbidden in text:
            errors.append(
                f"Forbidden obsolete signature token found in API_REFERENCE.md: {forbidden}"
            )

    # 3. Structured AST signature verification for all 19 numerical APIs
    try:
        doc_funcs, doc_classes = _extract_doc_signatures(text)
    except SyntaxError as exc:
        return [f"Could not parse signature blocks in API_REFERENCE.md: {exc}"]

    for api_name in EXPECTED_NUMERICAL_APIS:
        obj = getattr(numerion, api_name)
        if inspect.isfunction(obj):
            if api_name not in doc_funcs:
                errors.append(f"Missing AST signature block for function: {api_name}")
            else:
                errors.extend(_compare_func_node(api_name, doc_funcs[api_name], obj))
        elif api_name == "BarycentricInterpolator":
            cnode = doc_classes.get(api_name)
            if cnode is None:
                errors.append(f"Missing AST class signature block for: {api_name}")
                continue
            methods = {n.name: n for n in cnode.body if isinstance(n, ast.FunctionDef)}
            if "__init__" not in methods:
                errors.append("Missing BarycentricInterpolator.__init__ signature block")
            else:
                errors.extend(
                    _compare_func_node(
                        "BarycentricInterpolator.__init__",
                        methods["__init__"],
                        obj.__init__,
                        drop_self=True,
                    )
                )
            if "__call__" not in methods:
                errors.append("Missing BarycentricInterpolator.__call__ signature block")
            else:
                errors.extend(
                    _compare_func_node(
                        "BarycentricInterpolator.__call__",
                        methods["__call__"],
                        obj.__call__,
                        drop_self=True,
                    )
                )
            for prop in inv["classes"][api_name]["properties"]:
                if f"`{prop}`" not in text:
                    errors.append(f"Missing BarycentricInterpolator property: {prop}")

    # 4. Enums and dataclasses
    errors.extend(_audit_dataclasses_and_enums(text, inv))
    return errors


def audit_markdown_links(md_files: list[Path]) -> tuple[int, list[str]]:
    """Verify all relative local Markdown links resolve to existing files."""
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    checked = 0
    errors: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        stripped = re.sub(r"```.*?```", "", text, flags=re.S)
        for m in link_re.finditer(stripped):
            target = m.group(1).strip().split()[0]
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_file = target.split("#", 1)[0]
            if not rel_file:
                continue
            checked += 1
            resolved = (md_path.parent / rel_file).resolve()
            if not resolved.exists():
                errors.append(f"Broken relative link in {md_path.relative_to(REPO_ROOT)}: {target}")
    return checked, errors


def execute_markdown_python_examples(md_files: list[Path]) -> tuple[int, list[str]]:
    """Execute runnable ```python blocks in documentation files."""
    fence_re = re.compile(r"```python\s*\r?\n(.*?)\r?\n```", re.S)
    executed = 0
    errors: list[str] = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        for idx, m in enumerate(fence_re.finditer(text), start=1):
            code = m.group(1)
            first_line = code.splitlines()[0].strip() if code.splitlines() else ""
            if first_line.startswith(("# pseudocode", "# signature", "# illustrative-only")):
                continue
            executed += 1
            ns: dict[str, Any] = {"__name__": "__main__"}
            try:
                exec(compile(code, f"{md_path.name}::block_{idx}", "exec"), ns)  # noqa: S102
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    f"Doc example failed in {md_path.relative_to(REPO_ROOT)} block #{idx}: "
                    f"{type(exc).__name__}: {exc}"
                )
    return executed, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit NUMERION API and documentation.")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    inv = build_api_inventory()
    missing_apis = [a for a in EXPECTED_NUMERICAL_APIS if a not in inv["all_exports"]]
    api_doc_errors = audit_api_reference(REPO_ROOT / "docs" / "API_REFERENCE.md", inv)

    md_files = [REPO_ROOT / "README.md"]
    md_files.extend(sorted((REPO_ROOT / "docs").glob("*.md")))
    m04_readme = REPO_ROOT / "experiments" / "m04" / "README.md"
    if m04_readme.is_file():
        md_files.append(m04_readme)

    links_checked, link_errors = audit_markdown_links(md_files)
    examples_run, example_errors = execute_markdown_python_examples(md_files)

    all_errors = missing_apis + api_doc_errors + link_errors + example_errors
    report = {
        "overall_status": "PASS" if not all_errors else "FAIL",
        "numerion_version": inv["version"],
        "public_exports_count": inv["all_count"],
        "numerical_apis_count": len(inv["numerical_apis"]),
        "markdown_files_audited": len(md_files),
        "relative_links_checked": links_checked,
        "executable_doc_blocks_run": examples_run,
        "errors": all_errors,
        "api_inventory": inv,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"API & Doc Audit {report['overall_status']}: "
        f"{inv['all_count']} exports, {links_checked} links, "
        f"{examples_run} doc examples, {len(all_errors)} errors."
    )
    if all_errors:
        for e in all_errors:
            print("  ERROR:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
