"""Authoritative NUMERION M05-R2 Unified Fault-Sensitivity (Mutation) Runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MUTATIONS: list[dict[str, str]] = [
    {
        "id": "M05R2-MUT-ROOT-01",
        "domain": "roots",
        "file": "src/numerion/roots.py",
        "description": "Bisection candidate enclosure replaced with abs(b - a)",
        "old": "        return max(left, right)",
        "new": "        return abs(b - a)",
        "test": (
            "tests/m05_r1/test_m05_r1_math_and_gates.py::TestRootsExpansion::"
            "test_bisect_candidate_enclosure_distinguished_from_width_and_half_width"
        ),
    },
    {
        "id": "M05R2-MUT-QUAD-01",
        "domain": "integration",
        "file": "src/numerion/integration.py",
        "description": "Simpson odd-subinterval parity check bypassed",
        "old": "    if n_i % 2 != 0:",
        "new": "    if False and n_i % 2 != 0:",
        "test": "tests/unit/test_integration.py",
    },
    {
        "id": "M05R2-MUT-QUAD-02",
        "domain": "integration",
        "file": "src/numerion/integration.py",
        "description": "Simpson interior odd-index weight corrupted (3 instead of 4)",
        "old": (
            "            elif i % 2 == 1:\n"
            "                yield fx\n"
            "                yield fx\n"
            "                yield fx\n"
            "                yield fx"
        ),
        "new": (
            "            elif i % 2 == 1:\n"
            "                yield fx\n"
            "                yield fx\n"
            "                yield fx"
        ),
        "test": (
            "tests/m05_r1/test_m05_r1_math_and_gates.py::TestQuadratureExpansion::"
            "test_simpson_exact_cubic_fraction_reference"
        ),
    },
    {
        "id": "M05R2-MUT-VER-01",
        "domain": "verifier",
        "file": "tools/verify_release.py",
        "description": "Stage validator skips non-PASS status check (isolated exit_code=0)",
        "old": '        if status != "PASS":',
        "new": '        if False and status != "PASS":',
        "test": (
            "tests/m05_r2/test_m05_r2_closure.py::TestM05R2Closure::"
            "test_isolated_fail_status_with_zero_exit_rejected"
        ),
    },
    {
        "id": "M05R2-MUT-VER-02",
        "domain": "verifier",
        "file": "tools/verify_release.py",
        "description": "Notebook validator skips aggregate-only record count check",
        "old": ("    if not isinstance(nbs, list) or len(nbs) != len(MANDATORY_NOTEBOOKS):"),
        "new": (
            "    if False and (not isinstance(nbs, list) or len(nbs) != len(MANDATORY_NOTEBOOKS)):"
        ),
        "test": (
            "tests/m05_r1/test_m05_r1_math_and_gates.py::"
            "TestReleaseVerifierCounterexamples::"
            "test_exact_aggregate_only_notebook_counterexample_rejected"
        ),
    },
    {
        "id": "M05R2-MUT-VER-03",
        "domain": "verifier",
        "file": "tools/verify_notebooks.py",
        "description": "PNG magic signature check bypassed (vs Pillow format validation)",
        "old": r'    if raw[:8] != b"\x89PNG\r\n\x1a\n":',
        "new": r'    if False and raw[:8] != b"\x89PNG\r\n\x1a\n":',
        "test": "tests/m05/test_m05_verifier_hardening.py",
        "expected_equivalent_note": (
            "Equivalent/redundant: Pillow Image.open().format != 'PNG' "
            "independently rejects non-PNG bytes."
        ),
    },
    {
        "id": "M05R2-MUT-VER-04",
        "domain": "verifier",
        "file": "tools/verify_release.py",
        "description": "Notebook validator skips overall_status consistency check",
        "old": (
            '    if "overall_status" in report and '
            'str(report.get("overall_status")).upper() != "PASS":'
        ),
        "new": (
            '    if False and "overall_status" in report and '
            'str(report.get("overall_status")).upper() != "PASS":'
        ),
        "test": (
            "tests/m05_r2/test_m05_r2_closure.py::TestM05R2Closure::"
            "test_counterexample_d_overall_status_fail_rejected"
        ),
    },
]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run_mutation(m: dict[str, str], repo_root: Path, python_exe: str) -> dict:
    rec: dict = {
        "id": m["id"],
        "domain": m["domain"],
        "file": m["file"],
        "description": m["description"],
        "test": m["test"],
        "classification": "NOT EXECUTED",
        "orig_sha256": None,
        "mutated_sha256": None,
        "match_count": 0,
        "baseline_rc": None,
        "compile_ok": False,
        "exit_code": None,
        "detail": "",
    }
    src_path = repo_root / m["file"]
    if not src_path.is_file():
        rec["classification"] = "INVALID"
        rec["detail"] = "Target file missing"
        return rec
    orig_text = src_path.read_text(encoding="utf-8")
    rec["orig_sha256"] = _sha256_bytes(orig_text.encode("utf-8"))
    cnt = orig_text.count(m["old"])
    rec["match_count"] = cnt
    if cnt != 1:
        rec["classification"] = "INVALID"
        rec["detail"] = f"Expected match_count=1, got {cnt}"
        return rec

    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = str(repo_root / "src")
    rb = subprocess.run(
        [python_exe, "-m", "pytest", m["test"], "-q", "--tb=short"],
        cwd=str(repo_root),
        env=env_base,
        capture_output=True,
        text=True,
        timeout=240,
    )
    rec["baseline_rc"] = rb.returncode
    if rb.returncode != 0:
        rec["classification"] = "INVALID"
        rec["detail"] = f"Baseline test failed (rc={rb.returncode})"
        return rec

    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "NUMERION"
        shutil.copytree(
            repo_root,
            ws,
            ignore=shutil.ignore_patterns(
                ".pytest_cache", ".ruff_cache", ".hypothesis", "__pycache__"
            ),
        )
        mut_file = ws / m["file"]
        mut_text = orig_text.replace(m["old"], m["new"], 1)
        mut_file.write_text(mut_text, encoding="utf-8")
        rec["mutated_sha256"] = _sha256_bytes(mut_text.encode("utf-8"))
        try:
            py_compile.compile(str(mut_file), doraise=True)
            rec["compile_ok"] = True
        except py_compile.PyCompileError as exc:
            rec["classification"] = "INVALID"
            rec["detail"] = f"Compile error: {exc}"
            return rec

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ws / "src")
        r = subprocess.run(
            [python_exe, "-m", "pytest", m["test"], "-q", "--tb=short"],
            cwd=str(ws),
            env=env,
            capture_output=True,
            text=True,
            timeout=240,
        )
        rec["exit_code"] = r.returncode
        tail = (r.stdout + "\n" + r.stderr).strip().splitlines()[-5:]
        rec["detail"] = " | ".join(tail)
        if r.returncode == 0:
            if "expected_equivalent_note" in m:
                rec["classification"] = "EQUIVALENT"
                rec["detail"] = m["expected_equivalent_note"]
            else:
                rec["classification"] = "SURVIVED"
        elif "AssertionError" in (r.stdout + r.stderr) or "FAILED" in (r.stdout + r.stderr):
            rec["classification"] = "KILLED"
        else:
            rec["classification"] = "INVALID"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    runner_sha = _sha256_bytes(Path(__file__).read_bytes())
    inv_sha = _sha256_bytes(json.dumps(MUTATIONS, sort_keys=True).encode("utf-8"))
    results = []
    for m in MUTATIONS:
        res = run_mutation(m, args.repo_root.resolve(), sys.executable)
        mid, cls = res["id"], res["classification"]
        print(f"  {mid:20s}  {cls:10s}  base={res['baseline_rc']}  mut={res['exit_code']}")
        results.append(res)
    counts: dict[str, int] = {}
    for r in results:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    payload = {
        "campaign": "NUMERION-M05-R2 Unified Fault-Sensitivity Campaign",
        "runner_path": "tools/run_mutation_campaign.py",
        "runner_sha256": runner_sha,
        "inventory_sha256": inv_sha,
        "elapsed_s": round(time.time() - t0, 3),
        "total_defined": len(MUTATIONS),
        "counts": counts,
        "definitions": MUTATIONS,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {args.out} | counts={counts}")
    return 0 if counts.get("INVALID", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
