# NUMERION M03 Independent Reference Solutions (No `numerion` Imports)

Every solution below is a standalone Python 3.12+ reference implementation using only the Python standard library and NumPy. None of these implementations import `numerion`.

```python
from __future__ import annotations

from fractions import Fraction
import math
import sys
from typing import Callable

import numpy as np


# Exercise 1: Forward Euler Scalar Integrator
def my_euler_scalar(
    f: Callable[[float, float], float],
    t0: float,
    t1: float,
    y0: float,
    n_steps: int,
) -> tuple[list[float], list[float]]:
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    ts = [t0 + (t1 - t0) * i / n_steps for i in range(n_steps + 1)]
    ys = [float(y0)]
    y = float(y0)
    for i in range(n_steps):
        h = ts[i + 1] - ts[i]
        y = y + h * float(f(ts[i], y))
        ys.append(y)
    return ts, ys


# Exercise 2: Explicit Midpoint (RK2) Scalar Integrator
def my_rk2_scalar(
    f: Callable[[float, float], float],
    t0: float,
    t1: float,
    y0: float,
    n_steps: int,
) -> tuple[list[float], list[float]]:
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    ts = [t0 + (t1 - t0) * i / n_steps for i in range(n_steps + 1)]
    ys = [float(y0)]
    y = float(y0)
    for i in range(n_steps):
        h = ts[i + 1] - ts[i]
        t_mid = ts[i] + 0.5 * h
        k1 = float(f(ts[i], y))
        k2 = float(f(t_mid, y + 0.5 * h * k1))
        y = y + h * k2
        ys.append(y)
    return ts, ys


# Exercise 3: Classical 4-Stage RK4 Scalar Integrator
def my_rk4_scalar(
    f: Callable[[float, float], float],
    t0: float,
    t1: float,
    y0: float,
    n_steps: int,
) -> tuple[list[float], list[float]]:
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    ts = [t0 + (t1 - t0) * i / n_steps for i in range(n_steps + 1)]
    ys = [float(y0)]
    y = float(y0)
    for i in range(n_steps):
        h = ts[i + 1] - ts[i]
        t_mid = ts[i] + 0.5 * h
        k1 = float(f(ts[i], y))
        k2 = float(f(t_mid, y + 0.5 * h * k1))
        k3 = float(f(t_mid, y + 0.5 * h * k2))
        k4 = float(f(ts[i + 1], y + h * k3))
        y = y + (h / 6.0) * math.fsum((k1, 2.0 * k2, 2.0 * k3, k4))
        ys.append(y)
    return ts, ys


# Exercise 4: Empirical Convergence Order Estimator
def empirical_orders(step_sizes: list[float], errors: list[float]) -> list[float]:
    orders: list[float] = []
    for i in range(len(step_sizes) - 1):
        if errors[i] <= 0.0 or errors[i + 1] <= 0.0:
            raise ValueError("errors must be strictly positive")
        orders.append(math.log(errors[i] / errors[i + 1]) / math.log(step_sizes[i] / step_sizes[i + 1]))
    return orders


# Exercise 5: Vector System RK4 with Callback Isolation
def my_rk4_vector(
    f: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t1: float,
    y0: list[float],
    n_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    ts = np.linspace(t0, t1, n_steps + 1, dtype=np.float64)
    y_curr = np.array(y0, dtype=np.float64, copy=True)
    ys = np.empty((n_steps + 1, y_curr.size), dtype=np.float64)
    ys[0] = y_curr

    def _safe_eval(t: float, state: np.ndarray) -> np.ndarray:
        snap = np.array(state, dtype=np.float64, copy=True)
        snap.setflags(write=False)
        return np.array(f(float(t), snap), dtype=np.float64, copy=True)

    for i in range(n_steps):
        h = float(ts[i + 1] - ts[i])
        t_mid = float(ts[i] + 0.5 * h)
        k1 = _safe_eval(ts[i], y_curr)
        k2 = _safe_eval(t_mid, y_curr + 0.5 * h * k1)
        k3 = _safe_eval(t_mid, y_curr + 0.5 * h * k2)
        k4 = _safe_eval(ts[i + 1], y_curr + h * k3)
        y_curr = y_curr + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        ys[i + 1] = y_curr
    return ts, ys


# Exercise 6: Higher-Order ODE Reduction (Damped Driven Pendulum)
def pendulum_rhs(
    t: float, y: np.ndarray, damping: float = 0.1, drive: float = 0.2
) -> np.ndarray:
    return np.array(
        [float(y[1]), drive * math.cos(t) - damping * float(y[1]) - math.sin(float(y[0]))],
        dtype=np.float64,
    )


# Exercise 7: Stability Polynomial Evaluator
def stability_factor(method: str, z: complex) -> complex:
    if method == "euler":
        return 1.0 + z
    if method == "rk2":
        return 1.0 + z + 0.5 * z * z
    if method == "rk4":
        return 1.0 + z * (1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0)))
    raise ValueError(f"Unknown method: {method}")


# Exercise 8: Bisection Finder for RK4 Negative Real Stability Boundary z*
def find_rk4_real_stability_bound(tol: float = 1e-14) -> float:
    def g(z: float) -> float:
        return 1.0 + z * (0.5 + z * (1.0 / 6.0 + z / 24.0))

    lo, hi = -3.0, -2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if g(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return 0.5 * (lo + hi)


# Exercise 9: Harmonic Oscillator Energy Drift Tracker
def oscillator_energy_drift(y: np.ndarray) -> np.ndarray:
    energy = 0.5 * (y[:, 0] ** 2 + y[:, 1] ** 2)
    return energy - energy[0]


# Exercise 10: Stiff System Stability Step-Count Calculator
def min_stable_steps(
    t_span: tuple[float, float], min_neg_eigenvalue: float, method: str
) -> int:
    if min_neg_eigenvalue >= 0.0:
        raise ValueError("min_neg_eigenvalue must be strictly negative")
    bounds = {"euler": 2.0, "rk2": 2.0, "rk4": abs(find_rk4_real_stability_bound())}
    if method not in bounds:
        raise ValueError(f"Unknown method: {method}")
    return math.ceil(abs(t_span[1] - t_span[0]) * abs(min_neg_eigenvalue) / bounds[method])


# Exercise 11: Backward-Time Reversibility Verifier
def backward_reversibility_error(
    solver, f, t0: float, t1: float, y0: float, n_steps: int
) -> float:
    _, y_fwd = solver(f, t0, t1, y0, n_steps)
    _, y_bwd = solver(f, t1, t0, y_fwd[-1], n_steps)
    return abs(y_bwd[-1] - y0)


# Exercise 12: Equal-Evaluation-Budget Comparison Harness
def compare_equal_budget(
    f, exact_y1: float, t0: float, t1: float, y0: float, eval_budget: int
) -> dict[str, float]:
    if eval_budget <= 0 or eval_budget % 4 != 0:
        raise ValueError("eval_budget must be a positive multiple of 4")
    _, ye = my_euler_scalar(f, t0, t1, y0, eval_budget)
    _, y2 = my_rk2_scalar(f, t0, t1, y0, eval_budget // 2)
    _, y4 = my_rk4_scalar(f, t0, t1, y0, eval_budget // 4)
    return {
        "euler": abs(ye[-1] - exact_y1),
        "rk2": abs(y2[-1] - exact_y1),
        "rk4": abs(y4[-1] - exact_y1),
    }


# Exercise 13: Affine Overflow-Safe Time Grid & Distortion Guard
def build_validated_grid(
    t0: float, t1: float, n_steps: int, require_midpoints: bool = False
) -> tuple[np.ndarray, float]:
    h_nom = (t1 / n_steps) - (t0 / n_steps)
    if not math.isfinite(h_nom) or h_nom == 0.0:
        raise ArithmeticError("Unresolvable nominal step size")
    idx = np.arange(n_steps + 1, dtype=np.float64)
    alpha = idx / float(n_steps)
    grid = (1.0 - alpha) * t0 + alpha * t1
    grid[0] = t0
    grid[-1] = t1
    dt = np.diff(grid)
    if np.any(dt * h_nom <= 0.0) or np.any(np.abs(dt - h_nom) > 1e-3 * abs(h_nom)):
        raise ArithmeticError("Grid distortion exceeds 0.1% ceiling")
    if require_midpoints:
        t_mid = 0.5 * grid[:-1] + 0.5 * grid[1:]
        if np.any((t_mid - grid[:-1]) * h_nom <= 0.0) or np.any((grid[1:] - t_mid) * h_nom <= 0.0):
            raise ArithmeticError("Unresolvable interior midpoint")
    return grid, h_nom


# Exercise 14: Owned Valid-Prefix Failure Handler
def integrate_with_prefix_ownership(
    f, t0: float, t1: float, y0: float, n_steps: int
) -> dict:
    grid, _ = build_validated_grid(t0, t1, n_steps)
    ys = np.empty(n_steps + 1, dtype=np.float64)
    ys[0] = float(y0)
    for i in range(n_steps):
        k = float(f(float(grid[i]), float(ys[i])))
        if not math.isfinite(k):
            return {"success": False, "steps_taken": i, "t": grid[: i + 1].copy(), "y": ys[: i + 1].copy()}
        y_next = float(ys[i]) + float(grid[i + 1] - grid[i]) * k
        if not math.isfinite(y_next):
            return {"success": False, "steps_taken": i, "t": grid[: i + 1].copy(), "y": ys[: i + 1].copy()}
        ys[i + 1] = y_next
    return {"success": True, "steps_taken": n_steps, "t": grid, "y": ys}


# Exercise 15: Wider-Type Conversion & Distinct-Endpoint Collapse Guard (NU-D041)
def validate_real_and_endpoints(t0_raw, t1_raw) -> tuple[float, float]:
    def _checked_float(x) -> float:
        fx = float(x)
        if not math.isfinite(fx):
            raise ArithmeticError("Non-finite float64 conversion")
        if fx == 0.0 and x != 0:
            raise ArithmeticError("Nonzero wider-type value underflowed to 0.0")
        return fx

    t0 = _checked_float(t0_raw)
    t1 = _checked_float(t1_raw)
    if t0 == t1 and t0_raw != t1_raw:
        raise ArithmeticError("Distinct endpoints collapsed to identical float64 value")
    return t0, t1


# Exercise 16: Exact Cancellation Linear Update (NU-D039)
def exact_linear_update(y: float, dt: float, k: float) -> float:
    exact = Fraction(y) + Fraction(dt) * Fraction(k)
    if exact == 0:
        return 0.0
    out = float(exact)
    if abs(out) <= sys.float_info.min and Fraction(out) != exact:
        raise ArithmeticError("Inexact subnormal/zero cancellation intermediate")
    return out


# Exercise 17: Compensated RK4 Weighted Accumulation (NU-D040)
def compensated_rk4_increment(
    dt: float, k1: float, k2: float, k3: float, k4: float
) -> float:
    w = math.fsum((k1, 2.0 * k2, 2.0 * k3, k4))
    return (dt / 6.0) * w


# Exercise 18: Exponent-Balanced RK4 Update for Overflowing Slopes
def balanced_rk4_update(
    y: float, dt: float, k1: float, k2: float, k3: float, k4: float
) -> float:
    weighted = [(k1, 0), (k2, 1), (k3, 1), (k4, 0)]
    nz = []
    for k, shift in weighted:
        if k != 0.0:
            mk, ek = math.frexp(k)
            nz.append((mk, ek + shift))
    if not nz:
        return y
    e_max = max(ek for _, ek in nz)
    m_sum = math.fsum(math.ldexp(mk, ek - e_max) for mk, ek in nz)
    if m_sum == 0.0:
        return y
    m_dt, e_dt = math.frexp(dt)
    m_w, e_w = math.frexp(m_sum)
    m_6, e_6 = math.frexp(6.0)
    delta = math.ldexp((m_dt * m_w) / m_6, e_dt + e_max + e_w - e_6)
    return y + delta
```
