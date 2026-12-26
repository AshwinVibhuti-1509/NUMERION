"""M03-R1 scientific verification experiments (E-M03-01 through E-M03-12).

Preserves all original E-M03-01..E-M03-09 experiments and adds the complete
NU-D042 extensions:
- Exact recurrence stage oracle with Fraction references (E-M03-10)
- Endpoint + maximum sampled trajectory errors and eval counts (E-M03-01, E-M03-02)
- Equal-evaluation-budget comparison at 400 evals (E-M03-11)
- High-precision mpmath RK4 stability boundary z* (E-M03-12)
- Explicit blowup delayed-detection caveat (E-M03-08)
- Live NU-D039..NU-D041 extreme arithmetic reproductions (E-M03-09)
"""

from __future__ import annotations

import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np

from numerion import (
    NumerionNumericalError,
    estimate_convergence_order,
    euler,
    rk2,
    rk4,
)


def run_experiments() -> dict[str, Any]:
    """Execute experiments E-M03-01 through E-M03-12 and return structured results."""
    mp.mp.dps = 50
    results: dict[str, Any] = {}

    # E-M03-01: Scalar empirical global convergence order (endpoint + max sampled trajectory error)
    exact_e = float(mp.exp(1))
    steps = [20, 40, 80, 160]
    hs = [1.0 / n for n in steps]
    e01: dict[str, Any] = {
        "steps": steps,
        "step_sizes": hs,
        "note": "max_sampled_errors measures the maximum over discrete grid nodes, "
        "not a continuous-domain supremum.",
        "methods": {},
    }
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        errs_end: list[float] = []
        errs_max: list[float] = []
        evals_list: list[int] = []
        for n in steps:
            res = solver(lambda t, y: y, (0.0, 1.0), 1.0, n)
            exact_grid = np.exp(res.t)
            errs_end.append(abs(float(res.y[-1]) - exact_e))
            errs_max.append(float(np.max(np.abs(res.y - exact_grid))))
            evals_list.append(res.function_evaluations)
        e01["methods"][name] = {
            "errors": errs_end,
            "orders": list(estimate_convergence_order(hs, errs_end)),
            "max_sampled_errors": errs_max,
            "max_sampled_orders": list(estimate_convergence_order(hs, errs_max)),
            "function_evaluations": evals_list,
        }
    results["E-M03-01_scalar_convergence"] = e01

    # E-M03-02: Coupled 2D harmonic oscillator global convergence order (endpoint + max sampled)
    exact_osc = np.array([math.cos(1.0), -math.sin(1.0)], dtype=np.float64)

    def f_osc(t: float, y: np.ndarray) -> np.ndarray:
        del t
        return np.array([y[1], -y[0]], dtype=np.float64)

    e02: dict[str, Any] = {
        "steps": steps,
        "step_sizes": hs,
        "note": "max_sampled_errors_inf measures the discrete grid maximum infinity-norm error.",
        "methods": {},
    }
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        errs_v: list[float] = []
        errs_vmax: list[float] = []
        evals_v: list[int] = []
        for n in steps:
            res = solver(f_osc, (0.0, 1.0), [1.0, 0.0], n)
            ex_grid = np.column_stack([np.cos(res.t), -np.sin(res.t)])
            errs_v.append(float(np.linalg.norm(res.y[-1] - exact_osc, np.inf)))
            errs_vmax.append(float(np.max(np.linalg.norm(res.y - ex_grid, ord=np.inf, axis=1))))
            evals_v.append(res.function_evaluations)
        e02["methods"][name] = {
            "errors_inf": errs_v,
            "orders": list(estimate_convergence_order(hs, errs_v)),
            "max_sampled_errors_inf": errs_vmax,
            "max_sampled_orders": list(estimate_convergence_order(hs, errs_vmax)),
            "function_evaluations": evals_v,
        }
    results["E-M03-02_vector_oscillator_convergence"] = e02

    # E-M03-03: Non-autonomous linear (y' = t - y) & nonlinear logistic (y' = y*(1-y))
    exact_na = 2.0 - 1.0 + 2.0 * math.exp(-2.0)
    exact_log = 1.0 / (1.0 + math.exp(-2.0))
    e03: dict[str, Any] = {"non_autonomous": {}, "logistic": {}}
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        r_na = solver(lambda t, y: t - y, (0.0, 2.0), 1.0, 80)
        r_lg = solver(lambda t, y: y * (1.0 - y), (0.0, 2.0), 0.5, 80)
        e03["non_autonomous"][name] = {
            "y_end": float(r_na.y[-1]),
            "abs_error": abs(float(r_na.y[-1]) - exact_na),
        }
        e03["logistic"][name] = {
            "y_end": float(r_lg.y[-1]),
            "abs_error": abs(float(r_lg.y[-1]) - exact_log),
        }
    results["E-M03-03_non_autonomous_and_nonlinear"] = e03

    # E-M03-04: Backward-time integration reversibility ([0, 1] -> [1, 0])
    e04: dict[str, Any] = {}
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        fwd = solver(lambda t, y: y, (0.0, 1.0), 1.0, 100)
        bwd = solver(lambda t, y: y, (1.0, 0.0), float(fwd.y[-1]), 100)
        e04[name] = {
            "y_forward_end": float(fwd.y[-1]),
            "y_roundtrip_end": float(bwd.y[-1]),
            "roundtrip_error": abs(float(bwd.y[-1]) - 1.0),
        }
    results["E-M03-04_backward_time_reversibility"] = e04

    # E-M03-05: Dahlquist scalar absolute stability boundaries (y' = -20*y, y(0)=1)
    lam = -20.0
    z_grid = [-1.0, -2.0, -2.1, -2.70, -2.785, -2.90]
    e05_rows: list[dict[str, Any]] = []
    for z in z_grid:
        h = z / lam
        t_end = 10.0 * h
        row: dict[str, Any] = {"z": z, "h": h, "t_end": t_end}
        for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
            res = solver(lambda t, y: lam * y, (0.0, t_end), 1.0, 10)
            row[name] = {
                "y_end": float(res.y[-1]),
                "abs_y_end": abs(float(res.y[-1])),
                "bounded_le_1": abs(float(res.y[-1])) <= 1.0 + 1e-12,
            }
        e05_rows.append(row)
    r_s_acc = euler(lambda t, y: -y, (0.0, 1.0), 1.0, 1)
    results["E-M03-05_dahlquist_stability"] = {
        "rows": e05_rows,
        "stability_vs_accuracy_euler_z_minus_1": {
            "y_end": float(r_s_acc.y[-1]),
            "exact": math.exp(-1.0),
            "abs_error": abs(float(r_s_acc.y[-1]) - math.exp(-1.0)),
        },
    }

    # E-M03-06: Harmonic oscillator long-time energy drift over [0, 20*pi]
    t_long = 20.0 * math.pi
    n_long = 1000
    e06: dict[str, Any] = {"t_end": t_long, "n_steps": n_long, "methods": {}}
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        r_l = solver(f_osc, (0.0, t_long), [1.0, 0.0], n_long)
        energies = 0.5 * (r_l.y[:, 0] ** 2 + r_l.y[:, 1] ** 2)
        e06["methods"][name] = {
            "initial_energy": float(energies[0]),
            "final_energy": float(energies[-1]),
            "max_energy": float(np.max(energies)),
            "energy_drift": float(energies[-1] - energies[0]),
        }
    results["E-M03-06_harmonic_oscillator_energy_drift"] = e06

    # E-M03-07: Stiff 2D linear system (lambda1=-1, lambda2=-1000) on [0, 0.1]
    def f_stiff(t: float, y: np.ndarray) -> np.ndarray:
        del t
        return np.array([-1.0 * y[0], -1000.0 * y[1]], dtype=np.float64)

    e07: dict[str, Any] = {}
    for n_s in (30, 50, 80):
        h_s = 0.1 / n_s
        r_e = euler(f_stiff, (0.0, 0.1), [1.0, 1.0], n_s)
        r_4 = rk4(f_stiff, (0.0, 0.1), [1.0, 1.0], n_s)
        e07[f"N={n_s}"] = {
            "h": h_s,
            "z_fast": -1000.0 * h_s,
            "euler_y1_end": float(r_e.y[-1, 1]),
            "rk4_y1_end": float(r_4.y[-1, 1]),
            "exact_y1_end": math.exp(-100.0),
        }
    results["E-M03-07_stiff_system_step_restriction"] = e07

    # E-M03-08: Finite-time blowup y' = y^2, y(0)=1 on [0, 1.5]
    e08: dict[str, Any] = {
        "caveat": (
            "The exact IVP y'=y^2, y(0)=1 blows up at t=1. Finite numerical states "
            "computed at t > 1 are NOT valid approximations to the original IVP; this "
            "experiment demonstrates delayed detection of non-finite arithmetic, not "
            "reliable mathematical blowup localization."
        )
    }
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        r_b = solver(lambda t, y: y * y, (0.0, 1.5), 1.0, 150)
        e08[name] = {
            "success": r_b.success,
            "termination_reason": r_b.termination_reason.value,
            "steps_taken": r_b.steps_taken,
            "function_evaluations": r_b.function_evaluations,
            "last_valid_t": float(r_b.t[-1]),
            "last_valid_y": float(r_b.y[-1]),
        }
    results["E-M03-08_finite_time_blowup"] = e08

    # E-M03-09: Extreme-scale integrity + NU-D039..NU-D041 reproductions
    r_big = rk4(lambda t, y: 1e300, (0.0, 1e-299), 0.0, 10)
    r_tiny = rk4(lambda t, y: 1e-300, (0.0, 1e300), 0.0, 10)
    r_sym = rk4(lambda t, y: 1e-300, (-1e308, 1e308), 0.0, 4)
    try:
        euler(lambda t, y: 0.0, (1e16, 1e16 + 2.0), 0.0, 4)
        grid_rejected = False
    except NumerionNumericalError:
        grid_rejected = True

    # NU-D039 A reproduction
    u = math.ulp(0.0)
    a = 2.0**-970
    eps = 2.0**-52
    h39 = 1.0 + eps
    k39 = a * (1.0 - eps)
    r39 = euler(lambda t, y: k39 if t == 0.0 else 1e308 * y, (0.0, 2.0 * h39), -a, 2)

    # NU-D040 A reproduction
    r40a = rk4(lambda t, y: 1e100 * (1.0 - 2.0 * t) + 1.0, (0.0, 1.0), 0.0, 1)

    # NU-D040 B reproduction
    p_min = sys.float_info.min
    k40b = [p_min, p_min, p_min, p_min - u, 0.0, 0.0, 0.0, 0.0]
    c40b = [0]

    def _f40b(t: float, y: float) -> float:
        del t, y
        v = k40b[c40b[0]]
        c40b[0] += 1
        return v

    try:
        rk4(_f40b, (0.0, 2.0), -p_min, 2)
        d040b_rejected = False
    except NumerionNumericalError:
        d040b_rejected = True

    # NU-D041 A (Fraction) & NU-D041 B (distinct endpoint collapse)
    try:
        euler(lambda t, y: Fraction(1, 10**400), (0.0, 1e308), 0.0, 1)
        d041a_rejected = False
    except NumerionNumericalError:
        d041a_rejected = True

    c41b = [0]

    def _f41b(t: float, y: float) -> float:
        del t, y
        c41b[0] += 1
        return 1.0

    try:
        euler(_f41b, (2**53, 2**53 + 1), 0.0, 1)
        d041b_rejected = False
    except NumerionNumericalError:
        d041b_rejected = True

    results["E-M03-09_extreme_scale_integrity"] = {
        "case_big_dt_tiny_y_end": float(r_big.y[-1]),
        "case_tiny_k_huge_dt_y_end": float(r_tiny.y[-1]),
        "case_symmetric_wide_span_end_t": float(r_sym.t[-1]),
        "distorted_grid_rejected": grid_rejected,
        "nu_d039_recovered_y1": float(r39.y[1]),
        "nu_d039_expected_minus_ulp": -u,
        "nu_d039_evals": r39.function_evaluations,
        "nu_d040a_recovered_y1": float(r40a.y[-1]),
        "nu_d040a_evals": r40a.function_evaluations,
        "nu_d040b_unrepresentable_rejected": d040b_rejected,
        "nu_d040b_evals_before_reject": c40b[0],
        "nu_d041a_fraction_underflow_rejected": d041a_rejected,
        "nu_d041b_endpoint_collapse_rejected": d041b_rejected,
        "nu_d041b_callbacks_invoked": c41b[0],
    }

    # E-M03-10: Exact recurrence stage oracle (y' = t^2 + y^2, y(0)=1, h=0.5)
    hf = Fraction(1, 2)
    t0f, y0f = Fraction(0), Fraction(1)

    def f_nl_ex(t: Fraction, y: Fraction) -> Fraction:
        return t * t + y * y

    def f_nl_fl(t: float, y: float) -> float:
        return t * t + y * y

    k1_ex = f_nl_ex(t0f, y0f)
    y_eul_ex = y0f + hf * k1_ex
    k2_m_ex = f_nl_ex(t0f + hf / 2, y0f + (hf / 2) * k1_ex)
    y_rk2_ex = y0f + hf * k2_m_ex
    y_heun_ex = y0f + (hf / 2) * (k1_ex + f_nl_ex(t0f + hf, y0f + hf * k1_ex))
    k3_ex = f_nl_ex(t0f + hf / 2, y0f + (hf / 2) * k2_m_ex)
    k4_ex = f_nl_ex(t0f + hf, y0f + hf * k3_ex)
    y_rk4_ex = y0f + (hf / 6) * (k1_ex + 2 * k2_m_ex + 2 * k3_ex + k4_ex)

    stages_rec: dict[str, list[list[float]]] = {}
    computed_rec: dict[str, float] = {}
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        calls: list[list[float]] = []

        def _rec(t: float, y: float, _c: list[list[float]] = calls) -> float:
            val = f_nl_fl(t, y)
            _c.append([t, y, val])
            return val

        res_rec = solver(_rec, (0.0, 0.5), 1.0, 1)
        stages_rec[name] = calls
        computed_rec[name] = float(res_rec.y[-1])

    results["E-M03-10_exact_recurrence_stages"] = {
        "ivp": "y' = t^2 + y^2, y(0) = 1, h = 0.5",
        "fraction_reference": {
            "euler": str(y_eul_ex),
            "rk2_midpoint": str(y_rk2_ex),
            "heun_contrast": str(y_heun_ex),
            "rk4": str(y_rk4_ex),
        },
        "computed": computed_rec,
        "abs_error_vs_fraction": {
            "euler": abs(computed_rec["euler"] - float(y_eul_ex)),
            "rk2": abs(computed_rec["rk2"] - float(y_rk2_ex)),
            "rk4": abs(computed_rec["rk4"] - float(y_rk4_ex)),
        },
        "recorded_stages_t_y_k": stages_rec,
    }

    # E-M03-11: Equal-evaluation-budget comparison (400 evals: Euler N=400, RK2 N=200, RK4 N=100)
    e11: dict[str, Any] = {
        "budget_evaluations": 400,
        "ivp": "y' = y, y(0)=1 on [0, 1]",
        "methods": {},
    }
    for name, solver, n_b in [("euler", euler, 400), ("rk2", rk2, 200), ("rk4", rk4, 100)]:
        t_start = time.perf_counter()
        res_b = solver(lambda t, y: y, (0.0, 1.0), 1.0, n_b)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        ex_g = np.exp(res_b.t)
        e11["methods"][name] = {
            "n_steps": n_b,
            "function_evaluations": res_b.function_evaluations,
            "endpoint_error": abs(float(res_b.y[-1]) - exact_e),
            "max_sampled_error": float(np.max(np.abs(res_b.y - ex_g))),
            "runtime_ms": round(elapsed_ms, 4),
        }
    results["E-M03-11_equal_evaluation_budget"] = e11

    # E-M03-12: High-precision mpmath RK4 negative real stability boundary z*
    z_star = mp.findroot(lambda z: 1 + z / 2 + z**2 / 6 + z**3 / 24, mp.mpf("-2.8"))
    z_inside = -2.78529
    z_outside = -2.78530
    r_in = rk4(lambda t, y: z_inside * y, (0.0, 10.0), 1.0, 10)
    r_out = rk4(lambda t, y: z_outside * y, (0.0, 10.0), 1.0, 10)
    results["E-M03-12_stability_boundary_mpmath"] = {
        "mpmath_dps": 50,
        "z_star_exact_str": mp.nstr(z_star, 35),
        "z_star_float64": float(z_star),
        "inside_z": z_inside,
        "inside_abs_y10": abs(float(r_in.y[-1])),
        "outside_z": z_outside,
        "outside_abs_y10": abs(float(r_out.y[-1])),
        "caveats": (
            "Boundary stability (|R(z*)| = 1) does not imply asymptotic decay; "
            "binary64 boundary evaluation is approximate near z*; scalar Dahlquist "
            "amplification does not preclude transient growth in nonnormal vector systems."
        ),
    }

    return results


def main() -> None:
    """Run experiments and save JSON output."""
    out_dir = Path(__file__).resolve().parent
    results = run_experiments()
    out_path = out_dir / "m03_experiments_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
    for key in results:
        print(f"  [OK] {key}")


if __name__ == "__main__":
    main()
