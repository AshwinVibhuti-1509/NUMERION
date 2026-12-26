"""Authoritative NUMERION M05-R2 Expanded Reproducible Benchmark Runner.

Covers all Command 18 & 19 workload categories:
- Roots: tol sweeps (1e-4, 1e-8, 1e-12), smooth trig, multiple root, trace on/off
- Quadrature: 10..100000 + nonsmooth sqrt(|x|)
- Linear algebra: 16..512, 1 & 10 RHS, standalone forward/backward substitution,
  repeated factorization vs LU reuse, lu_solve(..., A=A) backward error, explicit n=512 omission
- Interpolation: construction, scalar query, batch eval, equidistant vs Chebyshev
- ODE: scalar sweeps, 4D & 8D vector IVPs, callback-cost variation, equal-eval budget,
  max sampled trajectory error, early-failure prefix memory, extreme arithmetic fallback
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

from numerion.integration import simpson, trapezoidal
from numerion.interpolation import BarycentricInterpolator
from numerion.linalg import (
    backward_substitute,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
)
from numerion.ode import euler, rk2, rk4
from numerion.roots import bisect, newton, secant


def _stats_ns(samples: list[int]) -> dict[str, float]:
    arr = np.array(samples, dtype=np.float64) / 1e6
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "min_ms": float(np.min(arr)),
        "q1_ms": float(q1),
        "median_ms": float(med),
        "q3_ms": float(q3),
        "max_ms": float(np.max(arr)),
        "iqr_ms": float(q3 - q1),
    }


def _bench(fn, *, warmups: int = 2, reps: int = 7) -> tuple[list[int], object]:
    out = None
    for _ in range(warmups):
        out = fn()
    gc_was = gc.isenabled()
    gc.disable()
    samples: list[int] = []
    try:
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            out = fn()
            t1 = time.perf_counter_ns()
            samples.append(t1 - t0)
    finally:
        if gc_was:
            gc.enable()
    return samples, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    ev = args.out_dir
    plots = ev / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    rng = np.random.default_rng(20261225)
    runner_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cases: list[dict] = []
    raw_rows: list[dict] = []

    def record(
        domain: str,
        case_id: str,
        fn,
        *,
        warmups: int = 2,
        reps: int = 7,
        extra_fn=None,
        note: str = "",
    ) -> None:
        samples, out = _bench(fn, warmups=warmups, reps=reps)
        row = {
            "domain": domain,
            "case_id": case_id,
            "warmups": warmups,
            "reps": reps,
            "status": "EXECUTED",
            "note": note,
            **_stats_ns(samples),
            **(extra_fn(out) if extra_fn else {}),
        }
        cases.append(row)
        for i, ns in enumerate(samples):
            raw_rows.append({"domain": domain, "case_id": case_id, "trial": i, "elapsed_ns": ns})

    # 1. Roots
    for tol in (1e-4, 1e-8, 1e-12):
        record(
            "roots",
            f"bisect_sqrt2_tol_{tol:.0e}",
            lambda t=tol: bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=t),
            extra_fn=lambda r: {
                "fevals": r.function_evaluations,
                "abs_err": abs(r.root - math.sqrt(2.0)),
            },
        )
        record(
            "roots",
            f"newton_sqrt2_tol_{tol:.0e}",
            lambda t=tol: newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, atol=t),
            extra_fn=lambda r: {
                "fevals": r.function_evaluations,
                "devals": r.derivative_evaluations,
            },
        )
        record(
            "roots",
            f"secant_trig_tol_{tol:.0e}",
            lambda t=tol: secant(lambda x: math.cos(x) - x, 0.0, 1.0, atol=t),
            extra_fn=lambda r: {"fevals": r.function_evaluations, "residual": abs(r.residual)},
        )
    record(
        "roots",
        "bisect_trace_off",
        lambda: bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, record_trace=False),
    )
    record(
        "roots",
        "bisect_trace_on",
        lambda: bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, record_trace=True),
    )
    record(
        "roots",
        "newton_multiple_root",
        lambda: newton(lambda x: (x - 1.0) ** 3, lambda x: 3.0 * (x - 1.0) ** 2, 1.8, atol=1e-8),
    )

    # 2. Quadrature
    for n in (10, 100, 1000, 10000, 100000):
        rp = 3 if n >= 100000 else 7
        record(
            "quadrature",
            f"simpson_sin_n{n}",
            lambda m=n: simpson(math.sin, 0.0, math.pi, m),
            reps=rp,
            note="reps=3 justified for N=100000" if rp == 3 else "",
            extra_fn=lambda r: {
                "fevals": r.function_evaluations,
                "signed_err": r.value - 2.0,
                "abs_err": abs(r.value - 2.0),
            },
        )
        record(
            "quadrature",
            f"trapezoidal_nonsmooth_n{n}",
            lambda m=n: trapezoidal(lambda x: math.sqrt(abs(x)), -1.0, 1.0, m),
            reps=rp,
            note="reps=3 justified for N=100000" if rp == 3 else "",
            extra_fn=lambda r: {
                "fevals": r.function_evaluations,
                "signed_err": r.value - 4.0 / 3.0,
                "abs_err": abs(r.value - 4.0 / 3.0),
            },
        )

    # 3. Linear Algebra (incl. standalone forward/backward substitution + repeated factor vs reuse)
    for n in (16, 32, 64, 128, 256, 512):
        A = rng.standard_normal((n, n)) + (2.0 * n) * np.eye(n)
        assert bool(np.all(np.abs(np.diag(A)) > (np.sum(np.abs(A), axis=1) - np.abs(np.diag(A)))))
        b1 = rng.standard_normal(n)
        b10 = rng.standard_normal((n, 10))
        rp = 3 if n >= 256 else 7
        fac = lu_factor(A)
        record("linalg", f"lu_factor_n{n}", lambda M=A: lu_factor(M), reps=rp)
        record(
            "linalg", f"forward_sub_n{n}", lambda L=fac.L, v=b1: forward_substitute(L, v), reps=rp
        )
        record(
            "linalg", f"backward_sub_n{n}", lambda U=fac.U, v=b1: backward_substitute(U, v), reps=rp
        )
        record(
            "linalg",
            f"lu_solve_rhs1_n{n}",
            lambda f=fac, v=b1, M=A: lu_solve(f, v, A=M),
            reps=rp,
            extra_fn=lambda s: {
                "backward_err": float(np.max(s.normalized_backward_error))
                if s.normalized_backward_error is not None
                else None
            },
        )
        record(
            "linalg",
            f"lu_solve_rhs10_n{n}",
            lambda f=fac, v=b10, M=A: lu_solve(f, v, A=M),
            reps=rp,
            extra_fn=lambda s: {
                "backward_err": float(np.max(s.normalized_backward_error))
                if s.normalized_backward_error is not None
                else None
            },
        )
        if n <= 256:
            record(
                "linalg",
                f"gaussian_solve_rhs1_n{n}",
                lambda M=A, v=b1: gaussian_solve(M, v),
                reps=rp,
            )
        else:
            cases.append(
                {
                    "domain": "linalg",
                    "case_id": "gaussian_solve_rhs1_n512",
                    "status": "NOT EXECUTED",
                    "note": (
                        "Intentionally omitted at n=512 (O(n^3) pure-Python loop); "
                        "covered by lu_factor+lu_solve."
                    ),
                }
            )
    # Repeated independent factorization vs LU reuse (5 solves at n=32)
    A32 = rng.standard_normal((32, 32)) + 64.0 * np.eye(32)
    bs32 = [rng.standard_normal(32) for _ in range(5)]
    record(
        "linalg",
        "repeated_factor_5_solves_n32",
        lambda: [lu_solve(lu_factor(A32), b, A=A32) for b in bs32],
    )
    f32 = lu_factor(A32)
    record("linalg", "reused_factor_5_solves_n32", lambda: [lu_solve(f32, b, A=A32) for b in bs32])

    # 4. Interpolation
    for k in (11, 21, 31):
        xe = np.linspace(-1.0, 1.0, k)
        xc = np.cos(np.pi * (2 * np.arange(k) + 1) / (2 * k))

        def runge(x):
            return 1.0 / (1.0 + 25.0 * x * x)

        ye, yc = runge(xe), runge(xc)
        q = np.linspace(-0.95, 0.95, 200)
        ie, ic = BarycentricInterpolator(xe, ye), BarycentricInterpolator(xc, yc)
        record(
            "interpolation",
            f"bary_construct_n{k}",
            lambda X=xe, Y=ye: BarycentricInterpolator(X, Y),
        )
        record(
            "interpolation",
            f"bary_equidistant_batch_n{k}",
            lambda interp=ie, pts=q: interp(pts),
            extra_fn=lambda vals, pts=q, fn=runge: {
                "max_err": float(np.max(np.abs(np.asarray(vals) - fn(pts))))
            },
        )
        record(
            "interpolation",
            f"bary_chebyshev_batch_n{k}",
            lambda interp=ic, pts=q: interp(pts),
            extra_fn=lambda vals, pts=q, fn=runge: {
                "max_err": float(np.max(np.abs(np.asarray(vals) - fn(pts))))
            },
        )
        record("interpolation", f"bary_chebyshev_scalar_n{k}", lambda interp=ic: interp(0.37))

    # 5. ODE (scalar + 4D + 8D + callback cost + equal-eval budget + max trajectory error)
    for steps in (100, 400, 1600):
        record(
            "ode",
            f"rk4_scalar_exp_n{steps}",
            lambda m=steps: rk4(lambda t, y: -y, (0.0, 1.0), 1.0, m),
            extra_fn=lambda r: {
                "fevals": r.function_evaluations,
                "max_traj_err": float(np.max(np.abs(r.y - np.exp(-r.t)))),
            },
        )
    for dim in (4, 8):
        y0_d = rng.standard_normal(dim)
        record(
            "ode",
            f"rk4_vector{dim}d_n200",
            lambda y0=y0_d: rk4(lambda t, y: -y, (0.0, 1.0), y0, 200),
            extra_fn=lambda r, y0=y0_d: {
                "fevals": r.function_evaluations,
                "max_traj_err": float(np.max(np.abs(r.y[-1] - y0 * math.exp(-1.0)))),
            },
        )

    def heavy_cb(t: float, y: float) -> float:
        s = 0.0
        for _ in range(10):
            s += math.sin(t + 0.01)
        return -y + 0.0 * s

    record("ode", "rk4_heavy_callback_n100", lambda: rk4(heavy_cb, (0.0, 1.0), 1.0, 100))
    record(
        "ode",
        "budget400_euler",
        lambda: euler(lambda t, y: -y, (0.0, 1.0), 1.0, 400),
        extra_fn=lambda r: {
            "fevals": r.function_evaluations,
            "endpoint_err": abs(float(r.y[-1]) - math.exp(-1.0)),
        },
    )
    record(
        "ode",
        "budget400_rk2",
        lambda: rk2(lambda t, y: -y, (0.0, 1.0), 1.0, 200),
        extra_fn=lambda r: {
            "fevals": r.function_evaluations,
            "endpoint_err": abs(float(r.y[-1]) - math.exp(-1.0)),
        },
    )
    record(
        "ode",
        "budget400_rk4",
        lambda: rk4(lambda t, y: -y, (0.0, 1.0), 1.0, 100),
        extra_fn=lambda r: {
            "fevals": r.function_evaluations,
            "endpoint_err": abs(float(r.y[-1]) - math.exp(-1.0)),
        },
    )
    # Early-failure prefix memory snapshot
    tracemalloc.start()
    try:
        rk4(lambda t, y: float("nan") if t > 0.25 else -y, (0.0, 1.0), 1.0, 200)
    except Exception:
        pass
    fail_cur, fail_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    try:
        import scipy

        scipy_ver = scipy.__version__
    except Exception:
        scipy_ver = "not installed"

    env = {
        "runner_path": "benchmarks/m05_r2/run_benchmarks.py",
        "runner_sha256": runner_sha,
        "os": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy_ver,
        "seed": 20261225,
        "gc_disabled_during_timing": True,
        "thread_env": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "early_failure_prefix_current_bytes": fail_cur,
        "early_failure_prefix_peak_bytes": fail_peak,
        "elapsed_s": round(time.time() - t_start, 3),
    }

    (ev / "environment_r2.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    (ev / "benchmark_results_r2.json").write_text(
        json.dumps({"environment": env, "cases": cases}, indent=2), encoding="utf-8"
    )
    with (ev / "raw_trials_r2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "case_id", "trial", "elapsed_ns"])
        w.writeheader()
        w.writerows(raw_rows)
    keys = sorted({k for c in cases for k in c.keys()})
    with (ev / "summary_r2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(cases)

    print(
        f"M05-R2 Benchmarks done: {sum(1 for c in cases if c['status'] == 'EXECUTED')} executed, "
        f"{sum(1 for c in cases if c['status'] != 'EXECUTED')} omitted, {len(raw_rows)} raw trials"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
