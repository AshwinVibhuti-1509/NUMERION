"""Comprehensive reproducible benchmark suite for NUMERION-M05.

Implements the accepted M00 BENCHMARK_PLAN.md methodology:
- ``time.perf_counter_ns()``
- Untimed warm-up invocations
- Multiple timed repetitions reporting min/Q1/median/Q3/IQR/max
- Seeded deterministic inputs (seed=42)
- Separate ``tracemalloc`` peak memory measurement
- Full raw trial CSV, summary CSV, JSON, and environment metadata
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

import numerion
from numerion import (
    BarycentricInterpolator,
    bisect,
    euler,
    gaussian_solve,
    lu_factor,
    lu_solve,
    newton,
    rk2,
    rk4,
    secant,
    simpson,
    trapezoidal,
)


def _stats(samples_ns: list[int]) -> dict[str, float]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1e6  # ms
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "min_ms": round(float(np.min(arr)), 6),
        "q1_ms": round(float(q1), 6),
        "median_ms": round(float(med), 6),
        "q3_ms": round(float(q3), 6),
        "iqr_ms": round(float(q3 - q1), 6),
        "max_ms": round(float(np.max(arr)), 6),
    }


def _time_fn(
    fn: Callable[[], Any],
    *,
    warmups: int = 2,
    reps: int = 7,
    inner: int = 1,
) -> tuple[list[int], Any]:
    last = None
    for _ in range(warmups):
        last = fn()
    gc.collect()
    samples: list[int] = []
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        for _ in range(inner):
            last = fn()
        t1 = time.perf_counter_ns()
        samples.append(max(1, (t1 - t0) // inner))
    return samples, last


def _peak_mem(fn: Callable[[], Any]) -> int:
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return int(peak)


def _record(
    raw_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    *,
    family: str,
    case: str,
    param: str,
    samples_ns: list[int],
    extra: dict[str, Any],
    peak_bytes: int | None = None,
) -> None:
    for idx, ns in enumerate(samples_ns):
        raw_rows.append({"family": family, "case": case, "param": param, "rep": idx, "time_ns": ns})
    st = _stats(samples_ns)
    row = {"family": family, "case": case, "param": param, **st, "peak_bytes": peak_bytes, **extra}
    summary_rows.append(row)


def run_suite(out_dir: Path, *, profile: str = "full") -> dict[str, Any]:
    t_suite = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    raw_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    if profile == "quick":
        root_tols = [1e-4, 1e-8]
        quad_ns = [10, 100, 1000]
        lin_ns = [16, 32, 64]
        lin_ks = [1, 10]
        interp_ns = [10, 25, 50]
        interp_ms = [100]
        ode_steps = [50, 200, 1000]
        reps = 5
    else:
        root_tols = [1e-4, 1e-8, 1e-12]
        quad_ns = [10, 100, 1000, 10000, 100000]
        lin_ns = [16, 32, 64, 128, 256, 512]
        lin_ks = [1, 10]
        interp_ns = [10, 25, 50, 100, 200]
        interp_ms = [100, 1000]
        ode_steps = [50, 200, 1000, 5000, 20000]
        reps = 7

    # 1. Root finding
    exact_root = math.sqrt(2.0)
    f = lambda x: x * x - 2.0  # noqa: E731
    df = lambda x: 2.0 * x  # noqa: E731
    for tol in root_tols:
        s, r = _time_fn(lambda t=tol: bisect(f, 1.0, 2.0, atol=t, rtol=t), reps=reps, inner=50)
        _record(
            raw_rows,
            summary_rows,
            family="roots",
            case="bisect",
            param=f"tol={tol}",
            samples_ns=s,
            extra={
                "iters": r.iterations,
                "fevals": r.function_evaluations,
                "abs_err": abs(r.root - exact_root),
            },
        )
        s, r = _time_fn(lambda t=tol: newton(f, df, 1.5, atol=t, rtol=t), reps=reps, inner=100)
        _record(
            raw_rows,
            summary_rows,
            family="roots",
            case="newton",
            param=f"tol={tol}",
            samples_ns=s,
            extra={
                "iters": r.iterations,
                "fevals": r.function_evaluations,
                "abs_err": abs(r.root - exact_root),
            },
        )
        s, r = _time_fn(lambda t=tol: secant(f, 1.0, 2.0, atol=t, rtol=t), reps=reps, inner=100)
        _record(
            raw_rows,
            summary_rows,
            family="roots",
            case="secant",
            param=f"tol={tol}",
            samples_ns=s,
            extra={
                "iters": r.iterations,
                "fevals": r.function_evaluations,
                "abs_err": abs(r.root - exact_root),
            },
        )

    # 2. Quadrature
    exact_int = 2.0  # integral_0^pi sin(x) dx
    for n in quad_ns:
        r_reps = 3 if n >= 100000 else reps
        s, r = _time_fn(
            lambda nn=n: trapezoidal(math.sin, 0.0, math.pi, nn),
            reps=r_reps,
            inner=(1 if n >= 1000 else 10),
        )
        mem = (
            _peak_mem(lambda nn=n: trapezoidal(math.sin, 0.0, math.pi, nn)) if n <= 10000 else None
        )
        _record(
            raw_rows,
            summary_rows,
            family="quadrature",
            case="trapezoidal",
            param=f"n={n}",
            samples_ns=s,
            peak_bytes=mem,
            extra={"fevals": r.function_evaluations, "abs_err": abs(r.value - exact_int)},
        )
        s, r = _time_fn(
            lambda nn=n: simpson(math.sin, 0.0, math.pi, nn),
            reps=r_reps,
            inner=(1 if n >= 1000 else 10),
        )
        mem = _peak_mem(lambda nn=n: simpson(math.sin, 0.0, math.pi, nn)) if n <= 10000 else None
        _record(
            raw_rows,
            summary_rows,
            family="quadrature",
            case="simpson",
            param=f"n={n}",
            samples_ns=s,
            peak_bytes=mem,
            extra={"fevals": r.function_evaluations, "abs_err": abs(r.value - exact_int)},
        )

    # 3. Dense linear algebra
    for n in lin_ns:
        M = rng.standard_normal((n, n))
        A = M + n * np.eye(n)  # strictly diagonally dominant well-conditioned
        lreps = 3 if n >= 256 else reps
        s_fac, fac = _time_fn(lambda a=A: lu_factor(a), warmups=1, reps=lreps)
        mem_fac = _peak_mem(lambda a=A: lu_factor(a)) if n <= 128 else None
        _record(
            raw_rows,
            summary_rows,
            family="linalg",
            case="lu_factor",
            param=f"n={n}",
            samples_ns=s_fac,
            peak_bytes=mem_fac,
            extra={"primary_bytes": int(fac.L.nbytes + fac.U.nbytes + fac.pivots.nbytes)},
        )
        for k in lin_ks:
            B = rng.standard_normal((n, k))
            b_arg = B[:, 0] if k == 1 else B
            s_sol, r_sol = _time_fn(
                lambda ff=fac, bb=b_arg: lu_solve(ff, bb), warmups=1, reps=lreps
            )
            _record(
                raw_rows,
                summary_rows,
                family="linalg",
                case=f"lu_solve_k{k}",
                param=f"n={n},k={k}",
                samples_ns=s_sol,
                extra={
                    "max_bwd_err": (
                        (
                            float(np.max(r_sol.normalized_backward_error))
                            if r_sol.normalized_backward_error is not None
                            else None
                        )
                        if r_sol.normalized_backward_error is not None
                        else None
                    )
                },
            )
            if n <= 256:
                s_g, r_g = _time_fn(
                    lambda a=A, bb=b_arg: gaussian_solve(a, bb), warmups=1, reps=lreps
                )
                _record(
                    raw_rows,
                    summary_rows,
                    family="linalg",
                    case=f"gaussian_solve_k{k}",
                    param=f"n={n},k={k}",
                    samples_ns=s_g,
                    extra={
                        "max_bwd_err": (
                            (
                                float(np.max(r_g.normalized_backward_error))
                                if r_g.normalized_backward_error is not None
                                else None
                            )
                            if r_g.normalized_backward_error is not None
                            else None
                        )
                    },
                )
            s_np, _ = _time_fn(
                lambda a=A, bb=b_arg: np.linalg.solve(a, bb),
                warmups=2,
                reps=lreps,
                inner=(20 if n <= 64 else 5),
            )
            _record(
                raw_rows,
                summary_rows,
                family="linalg",
                case=f"numpy_solve_k{k}",
                param=f"n={n},k={k}",
                samples_ns=s_np,
                extra={"reference": "numpy.linalg.solve"},
            )

    # 4. Interpolation (Chebyshev nodes on [-1, 1])
    runge = lambda x: 1.0 / (1.0 + 25.0 * x * x)  # noqa: E731
    for n in interp_ns:
        k_idx = np.arange(n, dtype=np.float64)
        nodes = np.cos((2.0 * k_idx + 1.0) * math.pi / (2.0 * n))
        vals = runge(nodes)
        ireps = 3 if n >= 200 else reps
        s_bld, interp = _time_fn(
            lambda xs=nodes, ys=vals: BarycentricInterpolator(xs, ys), warmups=1, reps=ireps
        )
        mem_bld = (
            _peak_mem(lambda xs=nodes, ys=vals: BarycentricInterpolator(xs, ys))
            if n <= 100
            else None
        )
        _record(
            raw_rows,
            summary_rows,
            family="interpolation",
            case="build_cheb",
            param=f"n={n}",
            samples_ns=s_bld,
            peak_bytes=mem_bld,
            extra={
                "stored_bytes": int(
                    interp.nodes.nbytes + interp.values.nbytes + interp.weights.nbytes
                )
            },
        )
        for m in interp_ms:
            q = np.linspace(float(nodes.min()), float(nodes.max()), m)
            s_ev, pred = _time_fn(lambda it=interp, qq=q: it(qq), warmups=1, reps=ireps)
            err = float(np.max(np.abs(pred - runge(q))))
            _record(
                raw_rows,
                summary_rows,
                family="interpolation",
                case=f"batch_eval_m{m}",
                param=f"n={n},m={m}",
                samples_ns=s_ev,
                extra={"max_sampled_err": err},
            )

    # 5. ODE solvers (scalar exponential decay y'=-y, y(0)=1 on [0, 1])
    exact_y1 = math.exp(-1.0)
    rhs = lambda t, y: -y  # noqa: E731
    for steps in ode_steps:
        oreps = 3 if steps >= 5000 else reps
        for name, fn in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
            s, r = _time_fn(
                lambda f0=fn, st=steps: f0(rhs, (0.0, 1.0), 1.0, st), warmups=1, reps=oreps
            )
            mem = (
                _peak_mem(lambda f0=fn, st=steps: f0(rhs, (0.0, 1.0), 1.0, st))
                if steps <= 1000
                else None
            )
            _record(
                raw_rows,
                summary_rows,
                family="ode",
                case=name,
                param=f"steps={steps}",
                samples_ns=s,
                peak_bytes=mem,
                extra={
                    "fevals": r.function_evaluations,
                    "endpoint_err": abs(float(r.y[-1]) - exact_y1),
                    "traj_bytes": int(r.t.nbytes + r.y.nbytes),
                },
            )

    # Environment metadata
    env_info = {
        "os": platform.platform(),
        "cpu_identifier": os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "cpu_count": os.cpu_count(),
        "python_version": sys.version,
        "numerion_version": numerion.__version__,
        "numpy_version": np.__version__,
        "profile": profile,
        "seed": 42,
        "gc_state": "collected_before_trials",
        "elapsed_seconds": round(time.perf_counter() - t_suite, 3),
    }

    (out_dir / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    (out_dir / "benchmark_results.json").write_text(
        json.dumps({"environment": env_info, "summary": summary_rows}, indent=2), encoding="utf-8"
    )
    with (out_dir / "raw_trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["family", "case", "param", "rep", "time_ns"])
        w.writeheader()
        w.writerows(raw_rows)
    if summary_rows:
        keys = sorted({k for r in summary_rows for k in r.keys()})
        with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(summary_rows)
    return {"environment": env_info, "summary_count": len(summary_rows), "raw_count": len(raw_rows)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["quick", "full"], default="full")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    res = run_suite(args.out_dir, profile=args.profile)
    print(
        f"Benchmarks ({args.profile}) complete: {res['summary_count']} cases, "
        f"{res['raw_count']} raw trials in {res['environment']['elapsed_seconds']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
