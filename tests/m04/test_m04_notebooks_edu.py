"""M04 educational tests: notebook runner negative paths and figure reproducibility.

Requires optional ``edu`` dependencies (``nbformat``, ``nbclient``, ``ipykernel``,
``matplotlib``). Executed non-skipped in the mandatory M04 Windows verification harness.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HAS_EDU_DEPS = all(
    importlib.util.find_spec(m) is not None
    for m in ("nbformat", "nbclient", "ipykernel", "matplotlib")
)


def _load_tool(name: str):
    path = REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_nb(nb_id: str, code: str, *, include_studio_meta: bool = True) -> dict:
    meta: dict = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if include_studio_meta:
        meta["numerion_studio"] = {"notebook_id": nb_id, "title": nb_id}
    return {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": f"{nb_id}-c0",
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(keepends=True),
            }
        ],
        "metadata": meta,
        "nbformat": 4,
        "nbformat_minor": 5,
    }


@unittest.skipUnless(
    HAS_EDU_DEPS, "Optional edu dependencies (nbformat/nbclient/ipykernel/matplotlib) unavailable"
)
class TestM04NotebookRunnerNegativePaths(unittest.TestCase):
    """Exercise all 7 required notebook runner pass and negative-path fixtures."""

    def test_all_seven_runner_scenarios(self) -> None:
        runner = _load_tool("verify_notebooks")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nb_dir = root / "nbs"
            nb_dir.mkdir()

            # 1. Valid notebook passes
            (nb_dir / "valid.ipynb").write_text(
                json.dumps(_make_nb("nb_valid", "x = 2 + 2\nassert x == 4\n")), encoding="utf-8"
            )
            rc, rep = runner.run_verification(
                nb_dir,
                root / "out_valid",
                timeout=30,
                inventory=[("nb_valid", "valid.ipynb")],
                fixture_mode=True,
                require_figures=False,
                require_provenance=False,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(rep["overall_status"], "PASS")
            self.assertEqual(rep["mode"], "FIXTURE_PARTIAL")
            self.assertFalse(rep["qualifies_as_studio_verification"])

            # 2. Failing assertion fails
            (nb_dir / "fail_assert.ipynb").write_text(
                json.dumps(_make_nb("nb_assert", "assert 1 == 2, 'deliberate assertion'\n")),
                encoding="utf-8",
            )
            rc, rep = runner.run_verification(
                nb_dir,
                root / "out_assert",
                timeout=30,
                inventory=[("nb_assert", "fail_assert.ipynb")],
                fixture_mode=True,
                require_figures=False,
                require_provenance=False,
            )
            self.assertNotEqual(rc, 0)
            self.assertEqual(rep["overall_status"], "FAIL")

            # 3. Unexpected exception fails
            (nb_dir / "fail_exc.ipynb").write_text(
                json.dumps(_make_nb("nb_exc", "1 / 0\n")), encoding="utf-8"
            )
            rc, rep = runner.run_verification(
                nb_dir,
                root / "out_exc",
                timeout=30,
                inventory=[("nb_exc", "fail_exc.ipynb")],
                fixture_mode=True,
                require_figures=False,
                require_provenance=False,
            )
            self.assertNotEqual(rc, 0)
            self.assertEqual(rep["overall_status"], "FAIL")

            # 4. Missing notebook from inventory fails
            rc, rep = runner.run_verification(
                nb_dir,
                root / "out_missing",
                timeout=30,
                inventory=[("nb_missing", "does_not_exist.ipynb")],
                fixture_mode=True,
                require_figures=False,
                require_provenance=False,
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(any("Missing" in e for e in rep["inventory_errors"]))

            # 5. Duplicate inventory ID fails
            rc, rep = runner.run_verification(
                nb_dir,
                root / "out_dup",
                timeout=30,
                inventory=[("nb_valid", "valid.ipynb"), ("nb_valid", "valid.ipynb")],
                fixture_mode=True,
                require_figures=False,
                require_provenance=False,
            )
            self.assertNotEqual(rc, 0)
            self.assertTrue(any("Duplicate" in e for e in rep["inventory_errors"]))

            # 6. Invalid metadata / structure fails
            (nb_dir / "bad_meta.ipynb").write_text(
                json.dumps(_make_nb("nb_bad", "x = 1\n", include_studio_meta=False)),
                encoding="utf-8",
            )
            rc, rep = runner.run_verification(
                nb_dir,
                root / "out_badmeta",
                timeout=30,
                inventory=[("nb_bad", "bad_meta.ipynb")],
                fixture_mode=True,
                require_figures=False,
                require_provenance=False,
            )
            self.assertNotEqual(rc, 0)
            self.assertEqual(rep["overall_status"], "FAIL")

            # 7. Deliberate timeout fails
            (nb_dir / "timeout.ipynb").write_text(
                json.dumps(_make_nb("nb_timeout", "import time\ntime.sleep(5)\n")),
                encoding="utf-8",
            )
            rc, rep = runner.run_verification(
                nb_dir,
                root / "out_timeout",
                timeout=2,
                inventory=[("nb_timeout", "timeout.ipynb")],
                fixture_mode=True,
                require_figures=False,
                require_provenance=False,
            )
            self.assertNotEqual(rc, 0)
            self.assertEqual(rep["overall_status"], "FAIL")

    def test_scientific_figure_generation_reproducible(self) -> None:
        gen = _load_tool("generate_scientific_figures")
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "figs"
            payload = gen.generate_all_figures(out_dir)
            self.assertEqual(payload["figure_count"], 15)
            self.assertTrue((out_dir / "figure_manifest.json").is_file())
            pngs = list(out_dir.glob("*.png"))
            self.assertEqual(len(pngs), 15)


if __name__ == "__main__":
    unittest.main()
