"""Reproducible Scientific Figure Gallery Generator for NUMERION Scientific Studio.

Generates 15 scientific figures (PNG + SVG vector editions) derived directly from
live NUMERION computations and writes ``experiments/m04/figures/figure_manifest.json``
recording source provenance, parameters, file sizes, and SHA-256 fingerprints.

Usage:
    python tools/generate_scientific_figures.py [--out-dir experiments/m04/figures]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Resolve repository root so experiments/m04/studio_style.py is importable without
# shadowing the installed ``numerion`` package.
REPO_ROOT = Path(__file__).resolve().parents[1]
STUDIO_DIR = REPO_ROOT / "experiments" / "m04"
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

from studio_style import METHOD_STYLES, PALETTE, get_studio_rcparams, positive_finite_mask  # noqa: E402

import numerion  # noqa: E402
from numerion import (  # noqa: E402
    BarycentricInterpolator,
    bisect,
    euler,
    gaussian_solve,
    lu_factor,
    lu_solve,
    newton,
    normalized_backward_error,
    rk2,
    rk4,
    secant,
    simpson,
    trapezoidal,
)

SVG_FAMILIES: set[str] = {
    "fig01_root_convergence",
    "fig04_quadrature_convergence",
    "fig06_conditioning_errors",
    "fig08_runge_error_growth",
    "fig10_ode_convergence",
    "fig11_stability_regions",
    "fig13_case_study_rc",
    "fig15_case_study_thermal",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_fig(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    meta: dict[str, Any],
    manifest: list[dict[str, Any]],
) -> None:
    png_path = out_dir / f"{stem}.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    outputs: list[dict[str, Any]] = [
        {
            "filename": png_path.name,
            "format": "png",
            "size_bytes": png_path.stat().st_size,
            "sha256": _sha256(png_path),
        }
    ]
    if stem in SVG_FAMILIES:
        svg_path = out_dir / f"{stem}.svg"
        fig.savefig(svg_path, bbox_inches="tight")
        outputs.append(
            {
                "filename": svg_path.name,
                "format": "svg",
                "size_bytes": svg_path.stat().st_size,
                "sha256": _sha256(svg_path),
            }
        )
    plt.close(fig)
    entry = dict(meta)
    entry["id"] = stem
    entry["outputs"] = outputs
    entry["status"] = "GENERATED"
    manifest.append(entry)


def _chebyshev_lobatto(n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return np.sort(np.cos(np.pi * k / (n - 1)))


def generate_all_figures(out_dir: Path) -> dict[str, Any]:
    """Generate all 15 scientific figures and write figure_manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    manifest: list[dict[str, Any]] = []

    with plt.rc_context(get_studio_rcparams()):
        # --- Fig 01: Root-finding iteration convergence ---
        f_root = lambda x: math.cos(x) - x  # noqa: E731
        df_root = lambda x: -math.sin(x) - 1.0  # noqa: E731
        r_ref = bisect(f_root, 0.0, 1.0, atol=1e-15, rtol=1e-15).root
        assert r_ref is not None
        r_bis = bisect(f_root, 0.0, 1.0, atol=1e-12, rtol=1e-12, record_trace=True)
        r_new = newton(f_root, df_root, 0.5, atol=1e-12, rtol=1e-12, record_trace=True)
        r_sec = secant(f_root, 0.0, 1.0, atol=1e-12, rtol=1e-12, record_trace=True)

        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        for label, res, key in (
            (f"Bisection ({r_bis.function_evaluations} f-evals)", r_bis, "bisect"),
            (
                f"Newton ({r_new.function_evaluations} f + {r_new.derivative_evaluations} df)",
                r_new,
                "newton",
            ),
            (f"Secant ({r_sec.function_evaluations} f-evals)", r_sec, "secant"),
        ):
            assert res.trace is not None
            iters = np.array([e.iteration for e in res.trace], dtype=np.int64)
            errs = np.array([abs(e.x - r_ref) for e in res.trace], dtype=np.float64)
            mask = positive_finite_mask(errs)
            ax.semilogy(iters[mask], errs[mask], label=label, markersize=4.5, **METHOD_STYLES[key])
        ax.set_title(r"Root-Finding Convergence on $f(x) = \cos(x) - x$")
        ax.set_xlabel("Iteration $k$")
        ax.set_ylabel(r"Absolute error $|x_k - x^*|$ (positive entries)")
        ax.legend(loc="upper right")
        _save_fig(
            fig,
            out_dir,
            "fig01_root_convergence",
            {
                "source_experiment": "Notebook 01 / Root Finding Laboratory",
                "methods": ["bisect", "newton", "secant"],
                "parameters": {"f": "cos(x) - x", "bracket": [0.0, 1.0], "atol": 1e-12},
                "data_source": "Live NUMERION RootTraceEntry histories",
            },
            manifest,
        )

        # --- Fig 02: Bisection bracket evolution ---
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        assert r_bis.trace is not None
        k_show = min(14, len(r_bis.trace))
        ks = np.arange(1, k_show + 1)
        mids = np.array([r_bis.trace[i].x for i in range(k_show)])
        hw = np.array([float(r_bis.trace[i].step_or_enclosure or 0.0) for i in range(k_show)])
        ax.fill_between(
            ks, mids - hw, mids + hw, color=PALETTE["copper"], alpha=0.22, label="Enclosure band"
        )
        ax.plot(ks, mids, label="Midpoint $x_k$", markersize=4.5, **METHOD_STYLES["bisect"])
        ax.axhline(r_ref, label="Reference root $x^*$", **METHOD_STYLES["reference"])
        ax.set_title(r"Bisection Bracket Contraction on $f(x) = \cos(x) - x$")
        ax.set_xlabel("Iteration $k$")
        ax.set_ylabel("Interval and Midpoint Value")
        ax.legend(loc="upper right")
        _save_fig(
            fig,
            out_dir,
            "fig02_bisection_brackets",
            {
                "source_experiment": "Notebook 01 / Root Finding Laboratory",
                "methods": ["bisect"],
                "parameters": {"bracket": [0.0, 1.0], "iterations_shown": k_show},
                "data_source": "Live NUMERION BisectionResult trace",
            },
            manifest,
        )

        # --- Fig 03: Trapezoidal & Simpson geometric comparison ---
        xs_fine = np.linspace(0.0, math.pi, 400)
        ys_fine = np.sin(xs_fine)
        xs_nodes = np.linspace(0.0, math.pi, 5)
        ys_nodes = np.sin(xs_nodes)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
        ax1.plot(xs_fine, ys_fine, label=r"$\sin(x)$", **METHOD_STYLES["reference"])
        ax1.plot(xs_nodes, ys_nodes, label="Trapezoids ($n=4$)", **METHOD_STYLES["trapezoidal"])
        ax1.fill_between(xs_nodes, 0.0, ys_nodes, color=PALETTE["slate"], alpha=0.18)
        ax1.set_title("Composite Trapezoidal ($n=4$)")
        ax1.set_xlabel("$x$")
        ax1.set_ylabel("$f(x)$")
        ax1.legend(loc="lower center")

        ax2.plot(xs_fine, ys_fine, label=r"$\sin(x)$", **METHOD_STYLES["reference"])
        for i in (0, 2):
            sub_x = xs_nodes[i : i + 3]
            sub_y = ys_nodes[i : i + 3]
            poly = BarycentricInterpolator(sub_x, sub_y)
            px = np.linspace(sub_x[0], sub_x[-1], 100)
            py = np.asarray(poly(px), dtype=np.float64)
            lbl = "Simpson quadratics ($n=4$)" if i == 0 else None
            ax2.plot(px, py, label=lbl, color=PALETTE["copper"], linewidth=2.0)
            ax2.fill_between(px, 0.0, py, color=PALETTE["copper"], alpha=0.16)
        ax2.scatter(xs_nodes, ys_nodes, color=PALETTE["ink"], s=26, zorder=5)
        ax2.set_title("Composite Simpson ($n=4$)")
        ax2.set_xlabel("$x$")
        ax2.legend(loc="lower center")
        fig.suptitle(r"Geometric Comparison on $\int_0^\pi \sin(x)\,dx = 2$", y=1.02)
        _save_fig(
            fig,
            out_dir,
            "fig03_quadrature_geometry",
            {
                "source_experiment": "Notebook 02 / Numerical Integration Laboratory",
                "methods": ["trapezoidal", "simpson", "BarycentricInterpolator"],
                "parameters": {"integrand": "sin(x)", "interval": [0.0, math.pi], "n": 4},
                "data_source": "Analytical integrand and NUMERION quadratic panels",
            },
            manifest,
        )

        # --- Fig 04: Quadrature convergence ---
        exact_exp = math.e - 1.0
        ns = [4, 8, 16, 32, 64, 128, 256]
        hs = np.array([1.0 / n for n in ns])
        e_trap = np.array([abs(trapezoidal(math.exp, 0.0, 1.0, n).value - exact_exp) for n in ns])
        e_simp = np.array([abs(simpson(math.exp, 0.0, 1.0, n).value - exact_exp) for n in ns])
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        mt = positive_finite_mask(e_trap)
        ms = positive_finite_mask(e_simp)
        ax.loglog(
            hs[mt], e_trap[mt], label=r"Trapezoidal ($O(h^2)$)", **METHOD_STYLES["trapezoidal"]
        )
        ax.loglog(hs[ms], e_simp[ms], label=r"Simpson ($O(h^4)$)", **METHOD_STYLES["simpson"])
        ax.loglog(hs, 0.15 * hs**2, color=PALETTE["muted_ink"], linestyle=":", label=r"Slope $h^2$")
        ax.loglog(hs, 0.01 * hs**4, color=PALETTE["ochre"], linestyle=":", label=r"Slope $h^4$")
        ax.set_title(r"Quadrature Error Convergence on $\int_0^1 e^x\,dx = e - 1$")
        ax.set_xlabel("Subinterval width $h$")
        ax.set_ylabel("Absolute error")
        ax.legend(loc="lower right")
        _save_fig(
            fig,
            out_dir,
            "fig04_quadrature_convergence",
            {
                "source_experiment": "Notebook 02 / Numerical Integration Laboratory",
                "methods": ["trapezoidal", "simpson"],
                "parameters": {"integrand": "exp(x)", "interval": [0.0, 1.0], "n_list": ns},
                "data_source": "Live NUMERION trapezoidal and simpson runs",
            },
            manifest,
        )

        # --- Fig 05: Pivoted LU matrix structure ---
        a_demo = np.array(
            [
                [1e-12, 1.0, 2.0, -1.0],
                [2.0, 1.0, -1.0, 3.0],
                [-1.0, 3.0, 2.0, 1.0],
                [3.0, -2.0, 4.0, 2.0],
            ],
            dtype=np.float64,
        )
        fac = lu_factor(a_demo)
        pa = a_demo[fac.pivots, :]
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
        for ax, mat, title in (
            (axes[0], pa, r"$P A$ (pivots=" + str(fac.pivots.tolist()) + ")"),
            (axes[1], fac.L, r"Unit Lower $L$"),
            (axes[2], fac.U, r"Upper $U$"),
        ):
            im = ax.imshow(np.abs(mat), cmap="YlOrBr")
            ax.set_title(title, fontsize=10)
            ax.set_xticks(range(4))
            ax.set_yticks(range(4))
            for r in range(4):
                for c in range(4):
                    ax.text(
                        c,
                        r,
                        f"{mat[r, c]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.8,
                        color=PALETTE["ink"],
                    )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(r"Partial-Pivoted Factorization $PA = LU$ (Small-Pivot Guard)", y=1.03)
        _save_fig(
            fig,
            out_dir,
            "fig05_lu_structure",
            {
                "source_experiment": "Notebook 03 / Dense Linear Algebra Laboratory",
                "methods": ["lu_factor"],
                "parameters": {"matrix_shape": [4, 4], "small_pivot": 1e-12},
                "data_source": "Live NUMERION LUFactorization arrays",
            },
            manifest,
        )

        # --- Fig 06: Conditioning vs forward/backward error (Hilbert) ---
        import mpmath

        mpmath.mp.dps = 60
        dims = list(range(2, 12))
        conds: list[float] = []
        fwd_errs: list[float] = []
        bwd_errs: list[float] = []
        for n in dims:
            h_mat = np.array(
                [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)], dtype=np.float64
            )
            b_vec = np.ones(n, dtype=np.float64)
            sol = gaussian_solve(h_mat, b_vec)
            # Exact reference solution of the ACTUAL stored float64 matrix H and vector b
            h_mp = mpmath.matrix(
                [[mpmath.mpf(float(h_mat[i, j])) for j in range(n)] for i in range(n)]
            )
            b_mp = mpmath.matrix([mpmath.mpf(float(b_vec[i])) for i in range(n)])
            x_mp = mpmath.lu_solve(h_mp, b_mp)
            x_exact = np.array([float(x_mp[i]) for i in range(n)], dtype=np.float64)
            fwd = float(np.max(np.abs(sol.solution - x_exact)) / np.max(np.abs(x_exact)))
            bwd = float(normalized_backward_error(h_mat, sol.solution, b_vec))
            conds.append(float(np.linalg.cond(h_mat, np.inf)))
            fwd_errs.append(fwd)
            bwd_errs.append(bwd)

        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        mf = positive_finite_mask(fwd_errs)
        mb = positive_finite_mask(bwd_errs)
        dims_arr = np.array(dims)
        ax.semilogy(
            dims_arr[mf],
            np.array(fwd_errs)[mf],
            label="Relative forward error (mpmath ref)",
            **METHOD_STYLES["rk4"],
        )
        ax.semilogy(
            dims_arr[mb],
            np.array(bwd_errs)[mb],
            label="Normalized backward error",
            **METHOD_STYLES["euler"],
        )
        ax.semilogy(
            dims_arr,
            np.array(conds) * np.finfo(np.float64).eps,
            label=r"$\kappa_\infty(H_n)\,\varepsilon_{\mathrm{mach}}$ (NumPy ref)",
            **METHOD_STYLES["reference"],
        )
        ax.set_title(r"Hilbert Systems $H_n x = \mathbf{1}$: Backward Stability vs. Forward Error")
        ax.set_xlabel("Matrix dimension $n$")
        ax.set_ylabel("Error / Bound")
        ax.legend(loc="upper left")
        _save_fig(
            fig,
            out_dir,
            "fig06_conditioning_errors",
            {
                "source_experiment": "Notebook 03 / Dense Linear Algebra Laboratory",
                "methods": ["gaussian_solve", "normalized_backward_error"],
                "parameters": {"hilbert_dims": dims, "mpmath_dps": 60},
                "data_source": (
                    "Live NUMERION gaussian_solve vs 60-digit mpmath reference of stored H_n"
                ),
            },
            manifest,
        )

        # --- Fig 07: Equidistant vs Chebyshev interpolation on Runge ---
        runge = lambda x: 1.0 / (1.0 + 25.0 * x * x)  # noqa: E731
        xs_plot = np.linspace(-1.0, 1.0, 401)
        ys_true = runge(xs_plot)
        n_cmp = 15
        x_eq = np.linspace(-1.0, 1.0, n_cmp)
        x_ch = _chebyshev_lobatto(n_cmp)
        p_eq = BarycentricInterpolator(x_eq, runge(x_eq))
        p_ch = BarycentricInterpolator(x_ch, runge(x_ch))
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        ax.plot(xs_plot, ys_true, label=r"Runge $1/(1+25x^2)$", **METHOD_STYLES["reference"])
        ax.plot(
            xs_plot,
            np.asarray(p_eq(xs_plot)),
            label=f"Equidistant ($n={n_cmp}$)",
            color=PALETTE["crimson"],
            linestyle="--",
            linewidth=1.8,
        )
        ax.plot(
            xs_plot,
            np.asarray(p_ch(xs_plot)),
            label=f"Chebyshev ($n={n_cmp}$)",
            color=PALETTE["copper"],
            linestyle="-",
            linewidth=2.0,
        )
        ax.set_ylim(-0.6, 1.4)
        ax.set_title(r"Runge Function Interpolation ($n = 15$ Nodes)")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.legend(loc="upper center")
        _save_fig(
            fig,
            out_dir,
            "fig07_interpolation_nodes",
            {
                "source_experiment": "Notebook 04 / Polynomial Interpolation Laboratory",
                "methods": ["BarycentricInterpolator"],
                "parameters": {"function": "1/(1+25x^2)", "n": n_cmp},
                "data_source": "Live NUMERION BarycentricInterpolator",
            },
            manifest,
        )

        # --- Fig 08: Runge phenomenon error growth ---
        n_counts = [5, 9, 13, 17, 21, 25, 29, 33]
        err_eq_list: list[float] = []
        err_ch_list: list[float] = []
        x_grid = np.linspace(-1.0, 1.0, 1001)
        y_grid = runge(x_grid)
        for n in n_counts:
            xe = np.linspace(-1.0, 1.0, n)
            xc = _chebyshev_lobatto(n)
            pe = BarycentricInterpolator(xe, runge(xe))
            pc = BarycentricInterpolator(xc, runge(xc))
            err_eq_list.append(float(np.max(np.abs(np.asarray(pe(x_grid)) - y_grid))))
            err_ch_list.append(float(np.max(np.abs(np.asarray(pc(x_grid)) - y_grid))))
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.semilogy(
            n_counts, err_eq_list, label="Equidistant nodes", **METHOD_STYLES["equidistant"]
        )
        ax.semilogy(n_counts, err_ch_list, label="Chebyshev nodes", **METHOD_STYLES["chebyshev"])
        ax.set_title(r"Maximum Sampled Error vs. Node Count on $1/(1+25x^2)$")
        ax.set_xlabel("Number of interpolation nodes $n$")
        ax.set_ylabel("Max sampled error on 1001-point grid")
        ax.legend(loc="upper left")
        _save_fig(
            fig,
            out_dir,
            "fig08_runge_error_growth",
            {
                "source_experiment": "Notebook 04 / Polynomial Interpolation Laboratory",
                "methods": ["BarycentricInterpolator"],
                "parameters": {"node_counts": n_counts, "sample_grid": 1001},
                "data_source": "Live NUMERION BarycentricInterpolator evaluations",
            },
            manifest,
        )

        # --- Fig 09: Euler / RK2 / RK4 trajectories on y' = -y ---
        decay_f = lambda _t, y: -y  # noqa: E731
        t_fine = np.linspace(0.0, 4.0, 300)
        fig, ax = plt.subplots(figsize=(7.2, 4.3))
        ax.plot(t_fine, np.exp(-t_fine), label=r"Analytical $e^{-t}$", **METHOD_STYLES["reference"])
        for name, solver in (("euler", euler), ("rk2", rk2), ("rk4", rk4)):
            r = solver(decay_f, (0.0, 4.0), 1.0, 8)
            ax.plot(
                r.t, r.y, label=f"{name.upper()} ($h=0.5$)", markersize=5.0, **METHOD_STYLES[name]
            )
        ax.set_title(r"Explicit Fixed-Step ODE Trajectories on $y' = -y,\; y(0)=1$")
        ax.set_xlabel("$t$")
        ax.set_ylabel("$y(t)$")
        ax.legend(loc="upper right")
        _save_fig(
            fig,
            out_dir,
            "fig09_ode_trajectories",
            {
                "source_experiment": "Notebook 05 / Differential Equations Laboratory",
                "methods": ["euler", "rk2", "rk4"],
                "parameters": {"ivp": "y'=-y, y(0)=1", "t_span": [0.0, 4.0], "n_steps": 8},
                "data_source": "Live NUMERION euler, rk2, rk4 trajectories",
            },
            manifest,
        )

        # --- Fig 10: ODE convergence & equal evaluation budget ---
        step_list = [10, 20, 40, 80, 160, 320]
        h_ode = np.array([2.0 / n for n in step_list])
        y_ex = math.exp(-2.0)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.1))
        for name, solver in (("euler", euler), ("rk2", rk2), ("rk4", rk4)):
            errs_h = []
            evals_h = []
            for n in step_list:
                r = solver(decay_f, (0.0, 2.0), 1.0, n)
                errs_h.append(abs(float(r.y[-1]) - y_ex))
                evals_h.append(r.function_evaluations)
            errs_arr = np.array(errs_h)
            m = positive_finite_mask(errs_arr)
            ax1.loglog(h_ode[m], errs_arr[m], label=name.upper(), **METHOD_STYLES[name])
            ax2.loglog(np.array(evals_h)[m], errs_arr[m], label=name.upper(), **METHOD_STYLES[name])
        ax1.set_title("Endpoint Error vs. Step Size $h$")
        ax1.set_xlabel("Step size $h$")
        ax1.set_ylabel(r"$|y(2) - e^{-2}|$")
        ax1.legend(loc="lower right")
        ax2.set_title("Endpoint Error vs. Function Evaluations")
        ax2.set_xlabel("Total RHS evaluations")
        ax2.set_ylabel(r"$|y(2) - e^{-2}|$")
        ax2.legend(loc="lower left")
        fig.suptitle(r"ODE Global Convergence & Work-Precision ($y'=-y$ on $[0, 2]$)", y=1.02)
        _save_fig(
            fig,
            out_dir,
            "fig10_ode_convergence",
            {
                "source_experiment": "Notebook 05 & 06 / ODE Convergence and Cost",
                "methods": ["euler", "rk2", "rk4"],
                "parameters": {"t_span": [0.0, 2.0], "step_counts": step_list},
                "data_source": "Live NUMERION ODE solvers",
            },
            manifest,
        )

        # --- Fig 11: Absolute stability regions ---
        xr = np.linspace(-3.5, 1.0, 360)
        yi = np.linspace(-3.2, 3.2, 360)
        xx, yy = np.meshgrid(xr, yi)
        zz = xx + 1j * yy
        r1 = np.abs(1.0 + zz)
        r2 = np.abs(1.0 + zz + 0.5 * zz**2)
        r4 = np.abs(1.0 + zz + 0.5 * zz**2 + (zz**3) / 6.0 + (zz**4) / 24.0)
        fig, ax = plt.subplots(figsize=(6.8, 5.4))
        ax.contourf(xx, yy, r4, levels=[0.0, 1.0], colors=[PALETTE["copper"]], alpha=0.14)
        ax.contour(
            xx, yy, r1, levels=[1.0], colors=[PALETTE["slate"]], linestyles="--", linewidths=2.0
        )
        ax.contour(
            xx, yy, r2, levels=[1.0], colors=[PALETTE["sage"]], linestyles="-.", linewidths=2.0
        )
        ax.contour(
            xx, yy, r4, levels=[1.0], colors=[PALETTE["copper"]], linestyles="-", linewidths=2.2
        )
        ax.axhline(0.0, color=PALETTE["spine"], linewidth=0.8)
        ax.axvline(0.0, color=PALETTE["spine"], linewidth=0.8)
        # Legend proxy lines
        ax.plot([], [], label=r"Euler ($|1+z|\leq 1$, real $[-2, 0]$)", **METHOD_STYLES["euler"])
        ax.plot([], [], label=r"RK2 (real $[-2, 0]$)", **METHOD_STYLES["rk2"])
        ax.plot([], [], label=r"RK4 (real $[-2.7853, 0]$)", **METHOD_STYLES["rk4"])
        ax.set_aspect("equal", "box")
        ax.set_title("Sampled Absolute-Stability Regions ($|R(z)| \\leq 1$)")
        ax.set_xlabel(r"$\mathrm{Re}(z)$")
        ax.set_ylabel(r"$\mathrm{Im}(z)$")
        ax.legend(loc="upper left", fontsize=8.3)
        _save_fig(
            fig,
            out_dir,
            "fig11_stability_regions",
            {
                "source_experiment": "Notebook 06 / Numerical Stability",
                "methods": ["euler", "rk2", "rk4"],
                "parameters": {
                    "grid": [360, 360],
                    "re_range": [-3.5, 1.0],
                    "im_range": [-3.2, 3.2],
                },
                "data_source": "Sampled stability polynomial contours |R(z)| <= 1",
            },
            manifest,
        )

        # --- Fig 12: Harmonic oscillator phase portrait & energy drift ---
        osc_f = lambda _t, y: np.array([y[1], -y[0]], dtype=np.float64)  # noqa: E731
        y0_osc = np.array([1.0, 0.0], dtype=np.float64)
        t_end_osc = 4.0 * math.pi
        n_osc = 120
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.1))
        theta = np.linspace(0.0, 2.0 * math.pi, 300)
        ax1.plot(np.cos(theta), np.sin(theta), label="Exact orbit", **METHOD_STYLES["reference"])
        for name, solver in (("euler", euler), ("rk2", rk2), ("rk4", rk4)):
            r = solver(osc_f, (0.0, t_end_osc), y0_osc, n_osc)
            energy = 0.5 * (r.y[:, 0] ** 2 + r.y[:, 1] ** 2)
            drift = np.abs(energy - 0.5)
            ax1.plot(
                r.y[:, 0],
                r.y[:, 1],
                label=name.upper(),
                color=METHOD_STYLES[name]["color"],
                linestyle=METHOD_STYLES[name]["linestyle"],
                linewidth=1.8,
            )
            m = positive_finite_mask(drift)
            ax2.semilogy(
                r.t[m],
                drift[m],
                label=name.upper(),
                color=METHOD_STYLES[name]["color"],
                linestyle=METHOD_STYLES[name]["linestyle"],
                linewidth=1.8,
            )
        ax1.set_aspect("equal", "box")
        ax1.set_xlim(-2.2, 2.2)
        ax1.set_ylim(-2.2, 2.2)
        ax1.set_title("Phase Portrait $(u, v)$")
        ax1.set_xlabel("$u$")
        ax1.set_ylabel("$v$")
        ax1.legend(loc="upper right")
        ax2.set_title(r"Energy Error $|E(t) - E(0)|$")
        ax2.set_xlabel("$t$")
        ax2.set_ylabel(r"$|E(t) - 0.5|$")
        ax2.legend(loc="lower right")
        fig.suptitle(r"Harmonic Oscillator ($n=120$ on $[0, 4\pi]$): Non-Symplectic Drift", y=1.02)
        _save_fig(
            fig,
            out_dir,
            "fig12_harmonic_oscillator",
            {
                "source_experiment": "Notebook 05 & 06 / Harmonic Oscillator",
                "methods": ["euler", "rk2", "rk4"],
                "parameters": {"t_span": [0.0, t_end_osc], "n_steps": n_osc},
                "data_source": "Live NUMERION vector ODE trajectories",
            },
            manifest,
        )

        # --- Fig 13: Case Study 01 — RC circuit discharge & energy ---
        rc_f = lambda _t, v: -v / 1.0  # noqa: E731
        r_rc_e = euler(rc_f, (0.0, 5.0), 5.0, 20)
        r_rc_4 = rk4(rc_f, (0.0, 5.0), 5.0, 20)
        t_rc = np.linspace(0.0, 5.0, 300)
        v_rc_ex = 5.0 * np.exp(-t_rc)
        t_star = math.log(5.0)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.1))
        ax1.plot(t_rc, v_rc_ex, label="Analytical $5e^{-t}$", **METHOD_STYLES["reference"])
        ax1.plot(
            r_rc_e.t, r_rc_e.y, label="Euler ($n=20$)", markersize=4.0, **METHOD_STYLES["euler"]
        )
        ax1.plot(r_rc_4.t, r_rc_4.y, label="RK4 ($n=20$)", markersize=4.0, **METHOD_STYLES["rk4"])
        ax1.axhline(
            1.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.2, label="Threshold 1.0 V"
        )
        ax1.axvline(t_star, color=PALETTE["crimson"], linestyle=":", linewidth=1.2)
        ax1.set_title("Capacitor Voltage $V(t)$")
        ax1.set_xlabel("Time $t$ [s]")
        ax1.set_ylabel("Voltage $V$ [V]")
        ax1.legend(loc="upper right")

        p_rc = (v_rc_ex**2) / 1000.0
        e_stored = 0.5 * 0.001 * (v_rc_ex**2)
        ax2.plot(
            t_rc,
            e_stored * 1e3,
            label="Stored energy $E(t)$ [mJ]",
            color=PALETTE["copper"],
            linewidth=2.0,
        )
        ax2.plot(
            t_rc,
            p_rc * 1e3,
            label="Dissipated power $P(t)$ [mW]",
            color=PALETTE["slate"],
            linestyle="--",
            linewidth=1.8,
        )
        ax2.fill_between(t_rc, 0.0, p_rc * 1e3, color=PALETTE["slate"], alpha=0.14)
        ax2.set_title("Stored Energy & Dissipated Power")
        ax2.set_xlabel("Time $t$ [s]")
        ax2.set_ylabel("Energy [mJ] / Power [mW]")
        ax2.legend(loc="upper right")
        fig.suptitle(
            r"Case Study 01: Idealized RC Discharge ($R=1\,\mathrm{k}\Omega,\; C=1\,\mathrm{mF}$)",
            y=1.02,
        )
        _save_fig(
            fig,
            out_dir,
            "fig13_case_study_rc",
            {
                "source_experiment": "Notebook 07 / Case Study 01 (RC Circuit)",
                "methods": ["euler", "rk4", "bisect", "trapezoidal", "simpson"],
                "parameters": {"R": 1000.0, "C": 0.001, "V0": 5.0, "threshold_V": 1.0},
                "data_source": "Live NUMERION RC circuit simulation",
            },
            manifest,
        )

        # --- Fig 14: Case Study 02 — Synthetic sensor calibration ---
        v_model = lambda t: 0.5 + 0.01 * t + 2.0e-5 * t * t  # noqa: E731
        t_dense = np.linspace(0.0, 100.0, 250)
        v_dense = v_model(t_dense)
        rng = np.random.default_rng(42)
        t_eq15 = np.linspace(0.0, 100.0, 15)
        k_ch = np.arange(15, dtype=np.float64)
        t_ch15 = np.sort(50.0 + 50.0 * np.cos(np.pi * k_ch / 14.0))
        noise = rng.normal(0.0, 0.005, size=15)
        p_neq = BarycentricInterpolator(t_eq15, v_model(t_eq15) + noise)
        p_nch = BarycentricInterpolator(t_ch15, v_model(t_ch15) + noise)
        p_clean = BarycentricInterpolator(t_ch15, v_model(t_ch15))
        t_inv = bisect(lambda t: float(p_clean(t)) - 1.15, 0.0, 100.0, atol=1e-13, rtol=1e-13).root
        assert t_inv is not None

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.1))
        ax1.plot(t_dense, v_dense, label="Synthetic model $V(T)$", **METHOD_STYLES["reference"])
        ax1.scatter(
            [t_inv],
            [1.15],
            color=PALETTE["copper"],
            s=55,
            zorder=6,
            label=f"Inverse $T(1.15\\,\\mathrm{{V}})={t_inv:.2f}^\\circ\\mathrm{{C}}$",
        )
        ax1.axhline(1.15, color=PALETTE["copper"], linestyle=":", linewidth=1.2)
        ax1.axvline(t_inv, color=PALETTE["copper"], linestyle=":", linewidth=1.2)
        ax1.set_title("Clean Calibration & Inverse Root")
        ax1.set_xlabel(r"Temperature $T$ [$^\circ$C]")
        ax1.set_ylabel("Sensor Voltage $V$ [V]")
        ax1.legend(loc="upper left")

        ax2.plot(
            t_dense,
            np.abs(np.asarray(p_neq(t_dense)) - v_dense),
            label="Noisy equidistant ($n=15$)",
            color=PALETTE["crimson"],
            linestyle="--",
            linewidth=1.8,
        )
        ax2.plot(
            t_dense,
            np.abs(np.asarray(p_nch(t_dense)) - v_dense),
            label="Noisy Chebyshev ($n=15$)",
            color=PALETTE["copper"],
            linestyle="-",
            linewidth=1.9,
        )
        ax2.set_title(r"Synthetic Noise Amplification ($\sigma=5$ mV)")
        ax2.set_xlabel(r"Temperature $T$ [$^\circ$C]")
        ax2.set_ylabel(r"$|p_{\mathrm{noisy}}(T) - V_{\mathrm{true}}(T)|$ [V]")
        ax2.legend(loc="upper center")
        fig.suptitle("Case Study 02: Synthetic Thermal Sensor Calibration & Inversion", y=1.02)
        _save_fig(
            fig,
            out_dir,
            "fig14_case_study_sensor",
            {
                "source_experiment": "Notebook 08 / Case Study 02 (Synthetic Sensor Calibration)",
                "methods": ["BarycentricInterpolator", "bisect"],
                "parameters": {
                    "domain_C": [0.0, 100.0],
                    "v_obs": 1.15,
                    "seed": 42,
                    "sigma_V": 0.005,
                },
                "data_source": "Synthetic analytical sensor model + deterministic seeded noise",
            },
            manifest,
        )

        # --- Fig 15: Case Study 03 — Lumped 4-node thermal network ---
        g01, g12, g23, g13 = 8.0, 5.0, 4.0, 0.5
        g_amb = np.array([0.2, 0.4, 0.8, 3.5], dtype=np.float64)
        g_mat = np.array(
            [
                [g01 + g_amb[0], -g01, 0.0, 0.0],
                [-g01, g01 + g12 + g13 + g_amb[1], -g12, -g13],
                [0.0, -g12, g12 + g23 + g_amb[2], -g23],
                [0.0, -g13, -g23, g23 + g13 + g_amb[3]],
            ],
            dtype=np.float64,
        )
        cap = np.array([1.5, 6.0, 18.0, 12.0], dtype=np.float64)
        fac_th = lu_factor(g_mat)
        loads = {
            "Idle (11 W)": np.array([10.0, 1.0, 0.0, 0.0]),
            "Nominal (48 W)": np.array([45.0, 3.0, 0.0, 0.0]),
            "Peak (80 W)": np.array([75.0, 5.0, 0.0, 0.0]),
        }
        ss_dict = {
            k: lu_solve(fac_th, q + g_amb * 25.0, A=g_mat).solution for k, q in loads.items()
        }
        b_nom = loads["Nominal (48 W)"] + g_amb * 25.0
        ode_th = rk4(lambda _t, y: (b_nom - g_mat @ y) / cap, (0.0, 120.0), np.full(4, 25.0), 2400)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.1))
        node_labels = ["Die", "Spreader", "HS Base", "Fins"]
        x_idx = np.arange(4)
        width = 0.25
        for idx_s, (sname, col) in enumerate(
            (
                ("Idle (11 W)", PALETTE["slate"]),
                ("Nominal (48 W)", PALETTE["copper"]),
                ("Peak (80 W)", PALETTE["crimson"]),
            )
        ):
            ax1.bar(
                x_idx + (idx_s - 1) * width,
                ss_dict[sname],
                width=width,
                label=sname,
                color=col,
                alpha=0.88,
            )
        ax1.set_xticks(x_idx)
        ax1.set_xticklabels(node_labels)
        ax1.set_title("Steady-State Node Temperatures (LU Reuse)")
        ax1.set_ylabel(r"Temperature [$^\circ$C]")
        ax1.legend(loc="upper right", fontsize=8.2)

        styles_4 = [
            (PALETTE["copper"], "-"),
            (PALETTE["slate"], "--"),
            (PALETTE["sage"], "-."),
            (PALETTE["plum"], ":"),
        ]
        for i, nlabel in enumerate(node_labels):
            col, ls = styles_4[i]
            ax2.plot(ode_th.t, ode_th.y[:, i], label=nlabel, color=col, linestyle=ls, linewidth=1.9)
            ax2.axhline(
                ss_dict["Nominal (48 W)"][i], color=col, linestyle=":", linewidth=0.9, alpha=0.6
            )
        ax2.set_title("Nominal Transient Response (RK4) vs. Steady State")
        ax2.set_xlabel("Time $t$ [s]")
        ax2.set_ylabel(r"Temperature [$^\circ$C]")
        ax2.legend(loc="lower right", fontsize=8.3)
        fig.suptitle("Case Study 03: Lumped 4-Node Thermal Network Analysis", y=1.02)
        _save_fig(
            fig,
            out_dir,
            "fig15_case_study_thermal",
            {
                "source_experiment": "Notebook 09 / Case Study 03 (Thermal Network)",
                "methods": ["lu_factor", "lu_solve", "rk4"],
                "parameters": {"T_amb_C": 25.0, "horizon_s": 120.0, "rk4_steps": 2400},
                "data_source": "Live NUMERION LU steady-state and RK4 transient simulation",
            },
            manifest,
        )

    elapsed = time.perf_counter() - t_start
    payload = {
        "numerion_version": numerion.__version__,
        "numerion_file": str(Path(numerion.__file__).resolve()),
        "python_version": sys.version.split()[0],
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "figure_count": len(manifest),
        "elapsed_seconds": round(elapsed, 3),
        "figures": manifest,
    }
    manifest_path = out_dir / "figure_manifest.json"
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NUMERION Scientific Studio figures.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "m04" / "figures",
        help="Output directory for generated PNG/SVG figures and manifest.",
    )
    args = parser.parse_args()
    payload = generate_all_figures(args.out_dir)
    print(
        f"Generated {payload['figure_count']} scientific figures in {payload['elapsed_seconds']}s "
        f"-> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
