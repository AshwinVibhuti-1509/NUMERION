"""Applied Case Study 03 — Lumped 4-Node Thermal Network Analysis.

Educational lumped-parameter model (illustrative parameters, not a PDE/FEA solver):
Nodes:
  0: Processor Die        (C0 = 1.5 J/K)
  1: Heat Spreader        (C1 = 6.0 J/K)
  2: Heatsink Base        (C2 = 18.0 J/K)
  3: Fin Array            (C3 = 12.0 J/K)

Inter-node conductances [W/K]: g01 = 8.0, g12 = 5.0, g23 = 4.0, g13 = 0.5
Ambient conductances [W/K]   : g_amb = [0.2, 0.4, 0.8, 3.5], T_amb = 25.0 degC

Steady-state linear system:
    G * T = q + g_amb * T_amb
Transient ODE system:
    C * dT/dt = q + g_amb * T_amb - G * T

Demonstrates:
1. Steady-state temperatures via gaussian_solve and reusable lu_factor / lu_solve.
2. Multiple heat-load scenarios reusing a single LU factorization.
3. Residual and normalized backward-error diagnostics.
4. Parameter sensitivity to fin-array ambient conductance.
5. Transient response via classical RK4 approaching the steady-state equilibrium.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from numerion import (
    ODETerminationReason,
    gaussian_solve,
    lu_factor,
    lu_solve,
    normalized_backward_error,
    residual,
    rk4,
)

T_AMBIENT_C: float = 25.0
CAPACITANCES_J_PER_K: np.ndarray = np.array([1.5, 6.0, 18.0, 12.0], dtype=np.float64)
G_AMBIENT_W_PER_K: np.ndarray = np.array([0.2, 0.4, 0.8, 3.5], dtype=np.float64)


def build_conductance_matrix(g_fin_ambient: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric positive-definite conductance matrix G [W/K] and g_amb."""
    g01, g12, g23, g13 = 8.0, 5.0, 4.0, 0.5
    g_amb = np.array([0.2, 0.4, 0.8, g_fin_ambient], dtype=np.float64)
    g_mat = np.array(
        [
            [g01 + g_amb[0], -g01, 0.0, 0.0],
            [-g01, g01 + g12 + g13 + g_amb[1], -g12, -g13],
            [0.0, -g12, g12 + g23 + g_amb[2], -g23],
            [0.0, -g13, -g23, g23 + g13 + g_amb[3]],
        ],
        dtype=np.float64,
    )
    return g_mat, g_amb


def run_case_study() -> dict[str, Any]:
    """Execute the lumped thermal network case study with verification assertions."""
    g_mat, g_amb = build_conductance_matrix()

    # Three illustrative heat-load scenarios [W] applied to nodes [0..3]
    scenarios: dict[str, np.ndarray] = {
        "idle": np.array([10.0, 1.0, 0.0, 0.0], dtype=np.float64),
        "nominal": np.array([45.0, 3.0, 0.0, 0.0], dtype=np.float64),
        "peak": np.array([75.0, 5.0, 0.0, 0.0], dtype=np.float64),
    }

    # 1. Steady-state nominal solve via gaussian_solve
    b_nominal = scenarios["nominal"] + g_amb * T_AMBIENT_C
    direct_res = gaussian_solve(g_mat, b_nominal)
    assert float(direct_res.normalized_backward_error) < 1e-14

    # 2. Reusable LU factorization across all three heat-load scenarios
    fac = lu_factor(g_mat)
    assert not fac.near_singular
    steady_states: dict[str, list[float]] = {}
    backward_errors: dict[str, float] = {}
    for name, q_vec in scenarios.items():
        rhs = q_vec + g_amb * T_AMBIENT_C
        sol = lu_solve(fac, rhs, A=g_mat)
        res_vec = residual(g_mat, sol.solution, rhs)
        bwd = float(normalized_backward_error(g_mat, sol.solution, rhs))
        assert float(np.max(np.abs(res_vec))) < 1e-12
        assert bwd < 1e-14
        steady_states[name] = [float(v) for v in sol.solution]
        backward_errors[name] = bwd

    # Verify direct gaussian_solve and lu_solve agree on nominal load
    t_ss_nominal = np.asarray(steady_states["nominal"], dtype=np.float64)
    assert float(np.max(np.abs(direct_res.solution - t_ss_nominal))) < 1e-13

    # Verify global steady-state energy balance: sum(g_amb * (T - T_amb)) == sum(q)
    heat_rejected_w = float(np.sum(g_amb * (t_ss_nominal - T_AMBIENT_C)))
    heat_input_w = float(np.sum(scenarios["nominal"]))
    assert abs(heat_rejected_w - heat_input_w) < 1e-11

    # 3. Sensitivity: reduce fin-to-ambient thermal conductance by 25% (parameter perturbation)
    g_degraded, g_amb_deg = build_conductance_matrix(g_fin_ambient=3.5 * 0.75)
    b_deg = scenarios["nominal"] + g_amb_deg * T_AMBIENT_C
    t_ss_degraded = gaussian_solve(g_degraded, b_deg).solution
    die_temp_rise_c = float(t_ss_degraded[0] - t_ss_nominal[0])
    assert die_temp_rise_c > 0.0

    # 4. Transient response under nominal load from uniform T(0) = T_amb using RK4
    def dt_dt(_t: float, temp: np.ndarray) -> np.ndarray:
        net_flux = b_nominal - g_mat @ temp
        return net_flux / CAPACITANCES_J_PER_K

    t0_vec = np.full(4, T_AMBIENT_C, dtype=np.float64)
    # Educational/reference eigenvalue check of -C^{-1} G (NumPy reference, not a NUMERION solver):
    # modes ≈ [-6.99763105, -1.13849265, -0.74631003, -0.11201072] s^-1
    # RK4 real stability boundary z* ≈ -2.78529356 -> h_boundary ≈ 0.3980 s (h=0.05 s is inside)
    t_horizon_s = 120.0
    n_steps = 2400
    ode_res = rk4(dt_dt, (0.0, t_horizon_s), t0_vec, n_steps)
    assert ode_res.success and ode_res.termination_reason == ODETerminationReason.COMPLETED
    max_ss_diff_c = float(np.max(np.abs(ode_res.y[-1] - t_ss_nominal)))
    assert max_ss_diff_c < 1e-4

    return {
        "case_study": "Lumped 4-Node Thermal Network Analysis",
        "ambient_C": T_AMBIENT_C,
        "steady_states_C": steady_states,
        "backward_errors": backward_errors,
        "nominal_heat_input_W": heat_input_w,
        "nominal_heat_rejected_W": heat_rejected_w,
        "degraded_conductance_die_rise_C": die_temp_rise_c,
        "transient_horizon_s": t_horizon_s,
        "transient_steps": n_steps,
        "transient_final_C": [float(v) for v in ode_res.y[-1]],
        "transient_vs_steady_max_diff_C": max_ss_diff_c,
    }


def main() -> None:
    s = run_case_study()
    print("=== NUMERION Case Study 03: Lumped 4-Node Thermal Network ===")
    for name, temps in s["steady_states_C"].items():
        fmt = ", ".join(f"{t:.3f}" for t in temps)
        print(f"Steady-state {name:7s} [C]: [{fmt}] (bwd_err={s['backward_errors'][name]:.2e})")
    print(
        f"Energy balance (nom) : in={s['nominal_heat_input_W']:.3f} W, "
        f"out={s['nominal_heat_rejected_W']:.3f} W"
    )
    print(f"Fin conductance -25% die rise: +{s['degraded_conductance_die_rise_C']:.3f} C")
    print(
        f"Transient RK4 (120 s): max |T(120) - T_ss| = {s['transient_vs_steady_max_diff_C']:.3e} C"
    )
    print("CASE STUDY 03 ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
