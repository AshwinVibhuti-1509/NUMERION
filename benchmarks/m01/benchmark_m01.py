"""Reproducible M01-R1 performance and memory characterization benchmark.

Extends M01 benchmarking (§14) to measure:
- Root-finding timing and evaluation counts with trace disabled vs enabled.
- Quadrature scaling across ordinary subinterval counts (n = 100, 1_000, 10_000, 100_000)
  with numerical error alongside timing.
- Peak traced Python allocation (tracemalloc) for both quadrature methods.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

from numerion import (
    __version__,
    bisect,
    estimate_convergence_order,
    newton,
    secant,
    simpson,
    trapezoidal,
)


def _time_callable(fn, repeats: int) -> tuple[Any, dict[str, float]]:
    times_ms: list[float] = []
    last_res = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        last_res = fn()
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return last_res, {
        "repeats": repeats,
        "min_ms": min(times_ms),
        "median_ms": statistics.median(times_ms),
        "mean_ms": statistics.mean(times_ms),
        "max_ms": max(times_ms),
    }


def _measure_quadrature_memory(rule, n: int) -> dict[str, Any]:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        res = rule(math.sin, 0.0, math.pi, n)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "rule": rule.__name__,
        "subintervals": n,
        "function_evaluations": res.function_evaluations,
        "value": res.value,
        "abs_error_vs_2": abs(res.value - 2.0),
        "elapsed_ms": elapsed_ms,
        "peak_traced_bytes": peak_bytes,
    }


def run_benchmarks() -> dict[str, Any]:
    f = lambda x: math.cos(x) - x  # noqa: E731
    df = lambda x: -math.sin(x) - 1.0  # noqa: E731

    root_benchmarks: list[dict[str, Any]] = []
    for name, fn in (
        ("bisect_trace_off", lambda: bisect(f, 0.0, 1.0, record_trace=False)),
        ("bisect_trace_on", lambda: bisect(f, 0.0, 1.0, record_trace=True)),
        ("newton_trace_off", lambda: newton(f, df, 0.7, record_trace=False)),
        ("newton_trace_on", lambda: newton(f, df, 0.7, record_trace=True)),
        ("secant_trace_off", lambda: secant(f, 0.5, 1.0, record_trace=False)),
        ("secant_trace_on", lambda: secant(f, 0.5, 1.0, record_trace=True)),
    ):
        res, stats = _time_callable(fn, 200)
        root_benchmarks.append(
            {
                "benchmark": name,
                "iterations": res.iterations,
                "function_evaluations": res.function_evaluations,
                "derivative_evaluations": res.derivative_evaluations,
                "trace_entries": 0 if res.trace is None else len(res.trace),
                **stats,
            }
        )

    quad_scaling: list[dict[str, Any]] = []
    for rule in (trapezoidal, simpson):
        for n, reps in ((100, 100), (1_000, 50), (10_000, 15), (100_000, 3)):
            res, stats = _time_callable(lambda r=rule, nn=n: r(math.sin, 0.0, math.pi, nn), reps)
            quad_scaling.append(
                {
                    "rule": rule.__name__,
                    "subintervals": n,
                    "function_evaluations": res.function_evaluations,
                    "abs_error_vs_2": abs(res.value - 2.0),
                    **stats,
                }
            )

    _, order_stats = _time_callable(
        lambda: estimate_convergence_order(
            [2.0 ** (-k) for k in range(1, 21)],
            [4.0 ** (-k) for k in range(1, 21)],
        ),
        200,
    )

    memory_checks = [
        _measure_quadrature_memory(trapezoidal, 10_000),
        _measure_quadrature_memory(trapezoidal, 100_000),
        _measure_quadrature_memory(simpson, 10_000),
        _measure_quadrature_memory(simpson, 100_000),
    ]

    return {
        "numerion_version": __version__,
        "checkpoint": "M01-R1",
        "python_version": sys.version,
        "platform": platform.platform(),
        "root_benchmarks": root_benchmarks,
        "quadrature_scaling": quad_scaling,
        "convergence_order_benchmark": {
            "benchmark": "estimate_convergence_order_len20",
            **order_stats,
        },
        "quadrature_memory_checks": memory_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NUMERION M01-R1 benchmarks.")
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Directory to save JSON/CSV results."
    )
    args = parser.parse_args()

    report = run_benchmarks()
    print("=== NUMERION M01-R1 Root-Finding Trace Overhead ===")
    for row in report["root_benchmarks"]:
        print(
            f"{row['benchmark']:18s} | median={row['median_ms']:.4f} ms "
            f"| iters={row['iterations']:2d} | f_evals={row['function_evaluations']:2d} "
            f"| df_evals={row['derivative_evaluations']:2d} | trace={row['trace_entries']:2d}"
        )

    print("\n=== NUMERION M01-R1 Quadrature Scaling (integral_0^pi sin(x) dx) ===")
    for row in report["quadrature_scaling"]:
        print(
            f"{row['rule']:12s} n={row['subintervals']:7d} | median={row['median_ms']:.4f} ms "
            f"| f_evals={row['function_evaluations']:7d} | |err|={row['abs_error_vs_2']:.3e}"
        )

    print("\n=== Quadrature Streaming Memory Checks (tracemalloc) ===")
    for m in report["quadrature_memory_checks"]:
        print(
            f"{m['rule']:12s} n={m['subintervals']:7d} | peak={m['peak_traced_bytes']:7d} B "
            f"| elapsed={m['elapsed_ms']:.2f} ms | |err|={m['abs_error_vs_2']:.3e}"
        )

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "m01_r2_benchmarks.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        root_csv = args.out_dir / "m01_r2_root_benchmarks.csv"
        with root_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(report["root_benchmarks"][0].keys()))
            w.writeheader()
            w.writerows(report["root_benchmarks"])
        scale_csv = args.out_dir / "m01_r2_quadrature_scaling.csv"
        with scale_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(report["quadrature_scaling"][0].keys()))
            w.writeheader()
            w.writerows(report["quadrature_scaling"])
        mem_csv = args.out_dir / "m01_r2_quadrature_memory.csv"
        with mem_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(report["quadrature_memory_checks"][0].keys()))
            w.writeheader()
            w.writerows(report["quadrature_memory_checks"])


if __name__ == "__main__":
    main()
