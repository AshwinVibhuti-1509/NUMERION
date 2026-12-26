"""Applied Case Study 01 — Idealized RC Capacitor Discharge Simulation.

Mathematical model (lumped idealized circuit, illustrative parameters):
    dV/dt = -V / (R * C),    V(0) = V0
with R = 1000 Ohm, C = 0.001 F (tau = R*C = 1.0 s), V0 = 5.0 V.
Analytical solution: V(t) = V0 * exp(-t / tau).

Demonstrates:
1. Euler, RK2, and RK4 discharge simulations and observed refinement orders
   (empirical measurements on these grids, not proof of asymptotic convergence).
2. Threshold-crossing time V(t*) = 1.0 V via bisect on both:
   - the analytical voltage model (reference), and
   - a BarycentricInterpolator built from the numerical RK4 trajectory
     (explicitly distinguishing ODE + interpolation error from built-in event detection).
3. Dissipated energy integral int_0^T (V(t)^2 / R) dt via trapezoidal and simpson
   compared against exact stored-energy change E(0) - E(T), where E(t) = 0.5*C*V(t)^2.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from numerion import (
    BarycentricInterpolator,
    ODETerminationReason,
    absolute_error,
    bisect,
    estimate_convergence_order,
    euler,
    rk2,
    rk4,
    simpson,
    trapezoidal,
)

R_OHM: float = 1000.0
C_FARAD: float = 0.001
V0_VOLT: float = 5.0
TAU_SEC: float = R_OHM * C_FARAD  # 1.0 s
T_END_SEC: float = 5.0
V_THRESHOLD_VOLT: float = 1.0


def analytical_voltage(t: float) -> float:
    """Exact capacitor voltage V(t) = V0 * exp(-t / tau)."""
    return V0_VOLT * math.exp(-t / TAU_SEC)


def stored_energy(voltage: float) -> float:
    """Capacitor stored energy E = 0.5 * C * V^2 [J]."""
    return 0.5 * C_FARAD * voltage * voltage


def run_case_study() -> dict[str, Any]:
    """Execute the RC circuit case study with numerical verification assertions."""

    def dv_dt(_t: float, v: float) -> float:
        return -v / TAU_SEC

    # 1. Method comparison and convergence study
    step_counts = [10, 20, 40, 80, 160]
    step_sizes = [T_END_SEC / n for n in step_counts]
    v_exact_end = analytical_voltage(T_END_SEC)

    errors: dict[str, list[float]] = {"euler": [], "rk2": [], "rk4": []}
    evals: dict[str, list[int]] = {"euler": [], "rk2": [], "rk4": []}
    for n_steps in step_counts:
        for name, solver in (("euler", euler), ("rk2", rk2), ("rk4", rk4)):
            res = solver(dv_dt, (0.0, T_END_SEC), V0_VOLT, n_steps)
            assert res.success and res.termination_reason == ODETerminationReason.COMPLETED
            errors[name].append(absolute_error(float(res.y[-1]), v_exact_end))
            evals[name].append(res.function_evaluations)

    orders = {
        name: estimate_convergence_order(step_sizes, errors[name])
        for name in ("euler", "rk2", "rk4")
    }
    assert 0.90 <= float(orders["euler"][-1]) <= 1.10
    assert 1.90 <= float(orders["rk2"][-1]) <= 2.10
    assert 3.90 <= float(orders["rk4"][-1]) <= 4.10

    # 2. Threshold crossing V(t*) = 1.0 V
    # Exact analytical threshold time: t* = -tau * ln(V_threshold / V0) = ln(5)
    t_star_exact = -TAU_SEC * math.log(V_THRESHOLD_VOLT / V0_VOLT)

    root_analytical = bisect(
        lambda t: analytical_voltage(t) - V_THRESHOLD_VOLT,
        0.0,
        T_END_SEC,
        atol=1e-13,
        rtol=1e-13,
    )
    assert root_analytical.converged and root_analytical.root is not None
    err_root_analytical = absolute_error(root_analytical.root, t_star_exact)
    assert err_root_analytical < 1e-12

    # Threshold on an interpolated numerical RK4 trajectory (not built-in event detection)
    rk4_traj = rk4(dv_dt, (0.0, T_END_SEC), V0_VOLT, 100)
    assert rk4_traj.success
    # Locate sign-change subinterval cleanly and interpolate a local 9-node window
    idx = int(np.searchsorted(-rk4_traj.y, -V_THRESHOLD_VOLT))
    lo = max(0, idx - 4)
    hi = min(len(rk4_traj.t), lo + 9)
    local_interp = BarycentricInterpolator(rk4_traj.t[lo:hi], rk4_traj.y[lo:hi])
    root_interp = bisect(
        lambda t: float(local_interp(t)) - V_THRESHOLD_VOLT,
        float(rk4_traj.t[idx - 1]),
        float(rk4_traj.t[idx]),
        atol=1e-12,
        rtol=1e-12,
    )
    assert root_interp.converged and root_interp.root is not None
    err_root_interp = absolute_error(root_interp.root, t_star_exact)
    assert err_root_interp < 1e-6

    # 3. Energy conservation check: int_0^T P(t) dt vs E(0) - E(T)
    delta_e_exact = stored_energy(V0_VOLT) - stored_energy(v_exact_end)
    power_fn = lambda t: (analytical_voltage(t) ** 2) / R_OHM  # noqa: E731
    q_trap = trapezoidal(power_fn, 0.0, T_END_SEC, 400)
    q_simp = simpson(power_fn, 0.0, T_END_SEC, 400)
    err_e_trap = absolute_error(q_trap.value, delta_e_exact)
    err_e_simp = absolute_error(q_simp.value, delta_e_exact)
    assert err_e_trap < 1e-5
    assert err_e_simp < 1e-10

    return {
        "case_study": "RC Circuit Capacitor Discharge (Idealized Model)",
        "parameters": {
            "R_ohm": R_OHM,
            "C_farad": C_FARAD,
            "V0_volt": V0_VOLT,
            "tau_sec": TAU_SEC,
            "T_end_sec": T_END_SEC,
            "V_threshold_volt": V_THRESHOLD_VOLT,
        },
        "v_exact_end": v_exact_end,
        "step_counts": step_counts,
        "endpoint_errors": errors,
        "empirical_orders_final": {k: float(v[-1]) for k, v in orders.items()},
        "threshold_exact_sec": t_star_exact,
        "threshold_analytical_bisect_sec": root_analytical.root,
        "threshold_analytical_error_sec": err_root_analytical,
        "threshold_rk4_interp_bisect_sec": root_interp.root,
        "threshold_rk4_interp_error_sec": err_root_interp,
        "energy_delta_exact_J": delta_e_exact,
        "energy_trapezoidal_J": q_trap.value,
        "energy_trapezoidal_err_J": err_e_trap,
        "energy_simpson_J": q_simp.value,
        "energy_simpson_err_J": err_e_simp,
    }


def main() -> None:
    summary = run_case_study()
    print("=== NUMERION Case Study 01: Idealized RC Circuit Discharge ===")
    print(f"V(5 s) exact          : {summary['v_exact_end']:.12e} V")
    print(f"Final orders (E/RK2/4): {summary['empirical_orders_final']}")
    print(
        f"Threshold t* (exact)  : {summary['threshold_exact_sec']:.12f} s "
        f"(analytical bisect err={summary['threshold_analytical_error_sec']:.2e} s, "
        f"RK4+interp err={summary['threshold_rk4_interp_error_sec']:.2e} s)"
    )
    print(
        f"Dissipated energy [J] : exact={summary['energy_delta_exact_J']:.12f}, "
        f"trap err={summary['energy_trapezoidal_err_J']:.2e}, "
        f"simp err={summary['energy_simpson_err_J']:.2e}"
    )
    print("CASE STUDY 01 ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
