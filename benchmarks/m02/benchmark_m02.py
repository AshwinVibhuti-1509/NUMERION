"""Reproducible M02 / M02-R1 performance and memory characterization benchmark.

Fixed seed (`20260425`) benchmark covering:
1. Fair equivalent-workload LU factorization + reuse vs fresh gaussian_solve (same k=20 RHS)
2. Single 2D RHS solve vs repeated 1D RHS solves (same k=20 RHS)
3. Triangular substitution fast path vs extreme-scale exponent-balanced fallback
4. Barycentric interpolator construction, ordinary chunked fast-path evaluation,
   and extreme-scale exponent-balanced fallback evaluation + peak traced memory

Outputs JSON and CSV summaries.
"""

from __future__ import annotations

import csv
import json
import math
import time
import tracemalloc
from pathlib import Path

import numpy as np

from numerion import (
    BarycentricInterpolator,
    backward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
)


def _time_fn(fn, repeats: int = 5) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(min(times))


def run_benchmarks() -> list[dict[str, object]]:
    rng = np.random.default_rng(20260425)
    rows: list[dict[str, object]] = []

    # 1. Fair equivalent-workload LU reuse vs fresh solves (n = 64, 128; identical k = 20 RHS)
    k_rhs = 20
    for n in (64, 128):
        A = rng.standard_normal((n, n)) + (2.0 * n) * np.eye(n)
        B = rng.standard_normal((n, k_rhs))
        t_factor = _time_fn(lambda A_=A: lu_factor(A_), repeats=3)
        fac = lu_factor(A)
        t_solve_2d = _time_fn(lambda f_=fac, B_=B: lu_solve(f_, B_), repeats=5)
        t_solve_1d_loop = _time_fn(
            lambda f_=fac, B_=B: [lu_solve(f_, B_[:, j]) for j in range(B_.shape[1])],
            repeats=3,
        )
        t_fresh_k20 = _time_fn(
            lambda A_=A, B_=B: [gaussian_solve(A_, B_[:, j]) for j in range(B_.shape[1])],
            repeats=2,
        )
        rows.append(
            {
                "benchmark": f"lu_factor_n{n}",
                "n": n,
                "rhs_count": k_rhs,
                "min_seconds": round(t_factor, 6),
                "notes": "Single partial-pivoting LU factorization (O(n^3))",
            }
        )
        rows.append(
            {
                "benchmark": f"lu_solve_2d_n{n}_k{k_rhs}",
                "n": n,
                "rhs_count": k_rhs,
                "min_seconds": round(t_solve_2d, 6),
                "notes": (
                    f"Reused LU with single 2D (n, {k_rhs}) RHS; "
                    f"total with factor={t_factor + t_solve_2d:.6f}s"
                ),
            }
        )
        rows.append(
            {
                "benchmark": f"lu_solve_1d_loop_n{n}_k{k_rhs}",
                "n": n,
                "rhs_count": k_rhs,
                "min_seconds": round(t_solve_1d_loop, 6),
                "notes": (
                    f"Reused LU with {k_rhs} sequential 1D solves; "
                    f"total with factor={t_factor + t_solve_1d_loop:.6f}s"
                ),
            }
        )
        rows.append(
            {
                "benchmark": f"gaussian_solve_fresh_n{n}_k{k_rhs}",
                "n": n,
                "rhs_count": k_rhs,
                "min_seconds": round(t_fresh_k20, 6),
                "notes": f"Equivalent-workload {k_rhs} fresh factorizations + solves",
            }
        )

    # 2. Triangular substitution: ordinary fast path vs extreme-scale balanced fallback (n=64)
    n_tri = 64
    U_norm = np.triu(rng.standard_normal((n_tri, n_tri))) + (2.0 * n_tri) * np.eye(n_tri)
    b_norm = rng.standard_normal(n_tri)
    t_tri_fast = _time_fn(lambda: backward_substitute(U_norm, b_norm), repeats=5)

    u_ulp = math.ulp(0.0)
    U_ext = U_norm.copy()
    U_ext[0, :] = 0.0
    U_ext[0, 0] = u_ulp
    U_ext[0, 1] = u_ulp
    b_ext = b_norm.copy()
    b_ext[0] = 0.0
    t_tri_fallback = _time_fn(lambda: backward_substitute(U_ext, b_ext), repeats=5)

    rows.append(
        {
            "benchmark": f"backward_sub_fast_path_n{n_tri}",
            "n": n_tri,
            "rhs_count": 1,
            "min_seconds": round(t_tri_fast, 6),
            "notes": "Ordinary scale vectorized fast path (0% fallback rows)",
        }
    )
    rows.append(
        {
            "benchmark": f"backward_sub_extreme_row_n{n_tri}",
            "n": n_tri,
            "rhs_count": 1,
            "min_seconds": round(t_tri_fallback, 6),
            "notes": "Single subnormal-diagonal row triggers exponent-balanced fallback",
        }
    )

    # 3. Barycentric construction vs chunked fast-path eval & extreme-scale fallback + memory
    for n_nodes in (50, 200):
        k = np.arange(n_nodes)
        nodes = np.cos((2 * k + 1) * np.pi / (2 * n_nodes))
        vals = 1.0 / (1.0 + 25.0 * nodes**2)
        t_build = _time_fn(lambda nd=nodes, vl=vals: BarycentricInterpolator(nd, vl), repeats=5)
        interp = BarycentricInterpolator(nodes, vals)
        qs = np.linspace(interp.domain[0], interp.domain[1], 10_000)

        tracemalloc.start()
        t_eval = _time_fn(lambda q_=qs, ip=interp: ip(q_), repeats=3)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        rows.append(
            {
                "benchmark": f"barycentric_build_n{n_nodes}",
                "n": n_nodes,
                "rhs_count": 0,
                "min_seconds": round(t_build, 6),
                "notes": "Barycentric weight construction (O(n^2))",
            }
        )
        rows.append(
            {
                "benchmark": f"barycentric_eval_fast_n{n_nodes}_m10000",
                "n": n_nodes,
                "rhs_count": 10000,
                "min_seconds": round(t_eval, 6),
                "notes": (
                    f"Chunked fast-path eval (0% fallback) peak_mem_kb={peak_bytes / 1024:.1f}"
                ),
            }
        )

    # Extreme-scale barycentric fallback characterization (m=1000 queries on NU-D029 extreme nodes)
    p_ext = BarycentricInterpolator([-1e308, 0.0, 1e-14, 1e308], [0.0, 0.0, 1.0, 0.0])
    qs_ext = np.linspace(1e-18, 1e-15, 1000)
    tracemalloc.start()
    t_eval_ext = _time_fn(lambda: p_ext(qs_ext), repeats=3)
    _, peak_ext_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rows.append(
        {
            "benchmark": "barycentric_eval_fallback_n4_m1000",
            "n": 4,
            "rhs_count": 1000,
            "min_seconds": round(t_eval_ext, 6),
            "notes": (
                "Extreme-scale per-query balanced fallback (100% fallback) "
                f"peak_mem_kb={peak_ext_bytes / 1024:.1f}"
            ),
        }
    )

    return rows


def main() -> None:
    rows = run_benchmarks()
    out_dir = Path(__file__).resolve().parent
    (out_dir / "benchmark_m02_results.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    with (out_dir / "benchmark_m02_results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["benchmark", "n", "rhs_count", "min_seconds", "notes"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
