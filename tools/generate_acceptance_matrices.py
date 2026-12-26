"""Generate ACCEPTANCE_MATRIX.md strictly from canonical acceptance_gates.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def generate_markdown(registry: dict, dispositions: dict[str, dict]) -> str:
    lines = [
        "# NUMERION Canonical Acceptance Matrix",
        "",
        "> Generated automatically from `acceptance_gates.json` (requirement definitions are",
        "> binding and separated from execution dispositions).",
        "",
        "## Part A — Original Command 15 / M04 Gates (`G01`–`G24`)",
        "",
        "| ID | Binding Definition | Disposition | Evidence / Notes |",
        "| --- | --- | --- | --- |",
    ]
    for g in registry["m04_gates"]:
        gid = g["id"]
        d = dispositions.get(gid, {"status": "NOT EXECUTED", "evidence": ""})
        lines.append(f"| {gid} | {g['definition']} | {d['status']} | {d.get('evidence', '')} |")
    lines += [
        "",
        "## Part B — NUMERION M05 / M05-R1 Gates (`M05-G01`–`M05-G34`)",
        "",
        "| ID | Binding Definition | Disposition | Evidence / Notes |",
        "| --- | --- | --- | --- |",
    ]
    for g in registry["m05_gates"]:
        gid = g["id"]
        d = dispositions.get(gid, {"status": "NOT EXECUTED", "evidence": ""})
        lines.append(f"| {gid} | {g['definition']} | {d['status']} | {d.get('evidence', '')} |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--dispositions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    reg = json.loads(args.registry.read_text(encoding="utf-8"))
    disp = json.loads(args.dispositions.read_text(encoding="utf-8"))
    args.output.write_text(generate_markdown(reg, disp), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
