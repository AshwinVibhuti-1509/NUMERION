"""M03-R1 runtime and memory benchmark suite for numerion.ode.

Records environment metadata, warm-up, raw repetition timings, min/median/max/p90,
evaluation counts, endpoint error, actual returned trajectory bytes, theoretical
primary trajectory bytes, and tracemalloc peak allocations across ordinary,
high-dimensional, costly-callback, balanced-fallback, cancellation-sensitive,
early-failure prefix-ownership, and reference SciPy cases.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from numerion import euler, rk2, rk4


def _measure(fn, *, warmups: int = 1, repeats: int = 5) -> dict[str, Any]:
    """Run warm-up, trace peak allocation, and collect raw repetition timings."""
    for _ in range(warmups):
        fn()

    tracemalloc.start()
    res = fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    raw_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        raw_ms.append(round((time.perf_counter() - t0) * 1000.0, 4))

    sorted_ms = sorted(raw_ms)
    p90_idx = min(len(sorted_ms) - 1, int(math.ceil(0.9 * len(sorted_ms))) - 1)
    return {
        "result": res,
        "warmups": warmups,
        "repeats": repeats,
        "raw_ms": raw_ms,
        "min_ms": sorted_ms[0],
        "median_ms": sorted_ms[len(sorted_ms) // 2],
        "p90_ms": sorted_ms[p90_idx],
        "max_ms": sorted_ms[-1],
        "tracemalloc_peak_bytes": int(peak_bytes),
    }


def run_benchmarks() -> dict[str, Any]:
    """Run extended M03-R1 benchmarks and return metadata + rows."""
    metadata = {
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
    rows: list[dict[str, Any]] = []
    exact_decay = math.exp(-0.5)

    def _add_row(
        case: str,
        callback_kind: str,
        dim: int,
        n_steps: int,
        method: str,
        stats: dict[str, Any],
        endpoint_error: float | None,
    ) -> None:
        res = stats["result"]
        actual_bytes = int(res.t.nbytes + res.y.nbytes)
        theo_bytes = (n_steps + 1) * (dim + 1) * 8
        rows.append(
            {
                "case": case,
                "callback_kind": callback_kind,
                "dim": dim,
                "n_steps": n_steps,
                "method": method,
                "warmups": stats["warmups"],
                "repeats": stats["repeats"],
                "min_ms": stats["min_ms"],
                "median_ms": stats["median_ms"],
                "p90_ms": stats["p90_ms"],
                "max_ms": stats["max_ms"],
                "function_evaluations": int(res.function_evaluations),
                "steps_taken": int(res.steps_taken),
                "endpoint_error": endpoint_error,
                "actual_trajectory_bytes": actual_bytes,
                "theoretical_trajectory_bytes": theo_bytes,
                "tracemalloc_peak_bytes": stats["tracemalloc_peak_bytes"],
                "raw_ms": stats["raw_ms"],
            }
        )

    # 1. Ordinary scalar integration
    for n_steps in (100, 1000, 5000):
        for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
            st = _measure(lambda s=solver, n=n_steps: s(lambda t, y: -0.5 * y, (0.0, 1.0), 1.0, n))
            err = abs(float(st["result"].y[-1]) - exact_decay)
            _add_row("scalar_decay", "cheap_linear", 1, n_steps, name, st, err)

    # 2. Ordinary & larger vector dimensions
    for dim in (2, 10, 50, 200):
        y0 = np.ones(dim, dtype=np.float64)
        for n_steps in (100, 1000):
            for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
                st = _measure(
                    lambda s=solver, n=n_steps, init=y0: s(
                        lambda t, y: -0.5 * y, (0.0, 1.0), init, n
                    )
                )
                err = float(np.max(np.abs(st["result"].y[-1] - exact_decay)))
                _add_row(f"vector_decay_d{dim}", "cheap_linear", dim, n_steps, name, st, err)

    # 3. Higher-cost trigonometric/transcendental callback (d=50, N=500)
    y0_50 = np.ones(50, dtype=np.float64)
    st_cost = _measure(
        lambda: rk4(
            lambda t, y: -0.5 * y + 0.01 * np.sin(t + y) * np.cos(y),
            (0.0, 1.0),
            y0_50,
            500,
        )
    )
    _add_row("vector_trig_d50", "transcendental_trig", 50, 500, "rk4", st_cost, None)

    # 4. Balanced extreme-scale fallback (k=1e300, dt=1e-300)
    st_bal = _measure(lambda: rk4(lambda t, y: 1e300, (0.0, 1e-299), 0.0, 100))
    _add_row(
        "balanced_extreme_scale",
        "constant_1e300",
        1,
        100,
        "rk4",
        st_bal,
        abs(float(st_bal["result"].y[-1]) - 10.0),
    )

    # 5. Cancellation-sensitive RK4 weighted sum (NU-D040 A)
    st_can = _measure(lambda: rk4(lambda t, y: 1e100 * (1.0 - 2.0 * t) + 1.0, (0.0, 1.0), 0.0, 1))
    _add_row(
        "rk4_cancellation_weighted",
        "cancelling_1e100",
        1,
        1,
        "rk4",
        st_can,
        abs(float(st_can["result"].y[-1]) - 2.0 / 3.0),
    )

    # 6. Controlled early numerical failure & failed-prefix ownership (N=10000, fails at step 10)
    def _f_early(t: float, y: np.ndarray) -> np.ndarray:
        return np.full_like(y, math.nan) if t >= 0.001 else np.zeros_like(y)

    st_fail = _measure(lambda: rk4(_f_early, (0.0, 1.0), np.zeros(10), 10000))
    assert st_fail["result"].t.base is None and st_fail["result"].y.base is None
    _add_row("early_failure_prefix_d10", "nan_trigger", 10, 10000, "rk4", st_fail, None)

    # 7. Qualified reference comparison: scipy.integrate.solve_ivp (adaptive RK45 != fixed-step RK4)
    y0_10 = np.ones(10, dtype=np.float64)
    t_eval = np.linspace(0.0, 1.0, 1001)
    st_sp = _measure(
        lambda: solve_ivp(lambda t, y: -0.5 * y, (0.0, 1.0), y0_10, method="RK45", t_eval=t_eval)
    )
    sp_res = st_sp["result"]
    rows.append(
        {
            "case": "vector_decay_d10",
            "callback_kind": "cheap_linear_adaptive_ref_not_equal_workload",
            "dim": 10,
            "n_steps": 1000,
            "method": "scipy_solve_ivp_RK45_ref",
            "warmups": st_sp["warmups"],
            "repeats": st_sp["repeats"],
            "min_ms": st_sp["min_ms"],
            "median_ms": st_sp["median_ms"],
            "p90_ms": st_sp["p90_ms"],
            "max_ms": st_sp["max_ms"],
            "function_evaluations": int(sp_res.nfev),
            "steps_taken": int(len(sp_res.t) - 1),
            "endpoint_error": float(np.max(np.abs(sp_res.y[:, -1] - exact_decay))),
            "actual_trajectory_bytes": int(sp_res.t.nbytes + sp_res.y.nbytes),
            "theoretical_trajectory_bytes": 1001 * 11 * 8,
            "tracemalloc_peak_bytes": st_sp["tracemalloc_peak_bytes"],
            "raw_ms": st_sp["raw_ms"],
        }
    )

    return {"metadata": metadata, "rows": rows}


def main() -> None:
    """Execute benchmarks and write CSV and JSON artifacts."""
    out_dir = Path(__file__).resolve().parent
    payload = run_benchmarks()
    rows = payload["rows"]

    csv_path = out_dir / "benchmark_m03_results.csv"
    fieldnames = [k for k in rows[0] if k != "raw_ms"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    json_path = out_dir / "benchmark_m03_results.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path} ({csv_path.stat().st_size} bytes)")
    print(f"Wrote {json_path} ({json_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
