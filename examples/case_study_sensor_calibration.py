"""Applied Case Study 02 — Synthetic Thermal Sensor Calibration & Inversion.

Synthetic analytical sensor response (illustrative educational model; not physical data):
    V(T) = 0.5 + 0.01*T + 0.00002*T^2,    0 <= T <= 100 degC
with strictly positive derivative dV/dT = 0.01 + 0.00004*T > 0 on [0, 100] degC.

Demonstrates:
1. Barycentric interpolation on equidistant vs Chebyshev calibration nodes.
2. Held-out analytical verification on dense test points.
3. Inverse calibration p(T) - V_obs = 0 via bisect on a validated monotonic bracket.
4. Input-perturbation sensitivity dT / dV compared against analytical inverse derivative.
5. Deterministic seeded synthetic noise demonstration illustrating why high-degree
   interpolation is NOT a statistical denoising method.
6. Explicit out-of-range extrapolation rejection (NumerionValidationError).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from numerion import (
    BarycentricInterpolator,
    NumerionValidationError,
    absolute_error,
    bisect,
)

T_MIN_C: float = 0.0
T_MAX_C: float = 100.0


def synthetic_sensor_voltage(temp_c: float | np.ndarray) -> float | np.ndarray:
    """Illustrative quadratic synthetic sensor model V(T) in Volts."""
    return 0.5 + 0.01 * temp_c + 2.0e-5 * (temp_c**2)


def exact_inverse_temperature(voltage_v: float) -> float:
    """Exact positive branch inverse T(V) for V(T) = 0.5 + 0.01*T + 2e-5*T^2."""
    # 2e-5 * T^2 + 0.01 * T + (0.5 - V) = 0
    a = 2.0e-5
    b = 0.01
    c = 0.5 - voltage_v
    disc = b * b - 4.0 * a * c
    return (-b + math.sqrt(disc)) / (2.0 * a)


def chebyshev_nodes(a: float, b: float, n: int) -> np.ndarray:
    """Chebyshev-Lobatto or first-kind nodes mapped to [a, b] (including endpoints)."""
    k = np.arange(n, dtype=np.float64)
    # Chebyshev-Lobatto includes exact endpoints 0 and 100 degC
    x_unit = np.cos(np.pi * k / (n - 1))
    nodes = 0.5 * (a + b) + 0.5 * (b - a) * x_unit
    return np.sort(nodes)


def run_case_study() -> dict[str, Any]:
    """Execute the synthetic sensor calibration case study with assertions."""
    # 1. Clean synthetic calibration on 9 equidistant vs 9 Chebyshev-Lobatto nodes
    n_nodes = 9
    t_eq = np.linspace(T_MIN_C, T_MAX_C, n_nodes)
    v_eq = np.asarray(synthetic_sensor_voltage(t_eq), dtype=np.float64)
    t_ch = chebyshev_nodes(T_MIN_C, T_MAX_C, n_nodes)
    v_ch = np.asarray(synthetic_sensor_voltage(t_ch), dtype=np.float64)

    interp_eq = BarycentricInterpolator(t_eq, v_eq)
    interp_ch = BarycentricInterpolator(t_ch, v_ch)

    # 2. Held-out verification on 201 points
    t_eval = np.linspace(T_MIN_C, T_MAX_C, 201)
    v_true = np.asarray(synthetic_sensor_voltage(t_eval), dtype=np.float64)
    max_err_eq = float(np.max(np.abs(np.asarray(interp_eq(t_eval)) - v_true)))
    max_err_ch = float(np.max(np.abs(np.asarray(interp_ch(t_eval)) - v_true)))
    # Degree-2 exact polynomial reproduced to near machine precision by 9-node interpolant
    assert max_err_eq < 1e-13
    assert max_err_ch < 1e-13

    # 3. Inverse calibration for V_obs = 1.15 V via bisect on validated bracket
    v_obs = 1.15
    assert float(interp_ch(T_MIN_C)) < v_obs < float(interp_ch(T_MAX_C))
    t_exact = exact_inverse_temperature(v_obs)
    inv_res = bisect(
        lambda t: float(interp_ch(t)) - v_obs,
        T_MIN_C,
        T_MAX_C,
        atol=1e-13,
        rtol=1e-13,
    )
    assert inv_res.converged and inv_res.root is not None
    inv_err = absolute_error(inv_res.root, t_exact)
    assert inv_err < 1e-11

    # 4. Perturbation sensitivity: delta_V = +0.002 V (2 mV)
    dv = 0.002
    inv_pert = bisect(
        lambda t: float(interp_ch(t)) - (v_obs + dv),
        T_MIN_C,
        T_MAX_C,
        atol=1e-13,
        rtol=1e-13,
    )
    assert inv_pert.converged and inv_pert.root is not None
    dt_observed = inv_pert.root - inv_res.root
    dv_dt_at_t = 0.01 + 4.0e-5 * t_exact
    dt_first_order = dv / dv_dt_at_t
    assert abs(dt_observed - dt_first_order) < 5e-4

    # 5. High-degree noisy synthetic data demonstration (fixed seed, NOT denoising)
    rng = np.random.default_rng(42)
    t_noisy_eq = np.linspace(T_MIN_C, T_MAX_C, 15)
    t_noisy_ch = chebyshev_nodes(T_MIN_C, T_MAX_C, 15)
    noise_sigma = 0.005  # 5 mV synthetic noise
    noise = rng.normal(0.0, noise_sigma, size=15)
    interp_noisy_eq = BarycentricInterpolator(
        t_noisy_eq, np.asarray(synthetic_sensor_voltage(t_noisy_eq)) + noise
    )
    interp_noisy_ch = BarycentricInterpolator(
        t_noisy_ch, np.asarray(synthetic_sensor_voltage(t_noisy_ch)) + noise
    )
    noisy_max_err_eq = float(np.max(np.abs(np.asarray(interp_noisy_eq(t_eval)) - v_true)))
    noisy_max_err_ch = float(np.max(np.abs(np.asarray(interp_noisy_ch(t_eval)) - v_true)))
    # Equidistant high-degree interpolation amplifies noise far worse than Chebyshev
    assert noisy_max_err_eq > noisy_max_err_ch

    # 6. Extrapolation rejection by default
    extrap_rejected = False
    try:
        interp_ch(110.0)
    except NumerionValidationError:
        extrap_rejected = True
    assert extrap_rejected

    return {
        "case_study": "Synthetic Thermal Sensor Calibration and Inversion",
        "data_provenance": "Synthetic analytical model V(T) = 0.5 + 0.01*T + 2e-5*T^2",
        "clean_max_sampled_err_eq_V": max_err_eq,
        "clean_max_sampled_err_ch_V": max_err_ch,
        "v_obs_V": v_obs,
        "t_exact_C": t_exact,
        "t_bisect_C": inv_res.root,
        "inverse_error_C": inv_err,
        "perturbation_dv_V": dv,
        "perturbation_dt_observed_C": dt_observed,
        "perturbation_dt_first_order_C": dt_first_order,
        "noisy_15node_max_err_eq_V": noisy_max_err_eq,
        "noisy_15node_max_err_ch_V": noisy_max_err_ch,
        "extrapolation_rejected": extrap_rejected,
    }


def main() -> None:
    s = run_case_study()
    print("=== NUMERION Case Study 02: Synthetic Sensor Calibration ===")
    print(
        f"Clean 9-node max sampled err : eq={s['clean_max_sampled_err_eq_V']:.2e} V, "
        f"cheb={s['clean_max_sampled_err_ch_V']:.2e} V"
    )
    print(
        f"Inverse V={s['v_obs_V']} V         : T={s['t_bisect_C']:.9f} C "
        f"(exact={s['t_exact_C']:.9f} C, err={s['inverse_error_C']:.2e} C)"
    )
    print(
        f"Sensitivity (+2 mV)          : dT={s['perturbation_dt_observed_C']:.6f} C "
        f"(1st-order={s['perturbation_dt_first_order_C']:.6f} C)"
    )
    print(
        f"Noisy 15-node amplification  : eq={s['noisy_15node_max_err_eq_V']:.4f} V vs "
        f"cheb={s['noisy_15node_max_err_ch_V']:.4f} V"
    )
    print(f"Extrapolation rejected       : {s['extrapolation_rejected']}")
    print("CASE STUDY 02 ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
