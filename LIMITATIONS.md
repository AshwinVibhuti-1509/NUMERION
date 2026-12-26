# Limitations

## M05 Verification & Environment Limitations
- **Python 3.12:** `NOT EXECUTED` on this host (only Python 3.13.17 installed; `py -0p` reports no Python 3.12).
- **NumPy 2.1.x Minimum Version:** Tested on NumPy `2.5.5`; NumPy `2.1.x` wheel not executed locally offline.
- **OS-Level External Network Denial:** `NOT EXECUTED` (static AST/source audit recorded `0` network hits; offline `--no-isolation` package build succeeded, which is distinct from OS firewall/namespace blocking).
- **Linux / macOS Native Execution:** `NOT EXECUTED` on this Windows 11 host.
- **SVG Validation Scope:** Structural XML validation only (`structural_xml_only`); no full SVG rasterization engine is claimed.
