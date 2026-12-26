"""Example: Scalar explicit fixed-step ODE solvers (Euler, Midpoint RK2, Classical RK4)."""

from __future__ import annotations

import math

from numerion import absolute_error, euler, rk2, rk4


def main() -> None:
    """Compare Euler, Midpoint RK2, and Classical RK4 on y' = y and logistic growth."""
    print("=== Scalar IVP 1: y' = y, y(0) = 1 on [0, 1] (exact = e) ===")
    exact_e = math.e
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        res = solver(lambda t, y: y, (0.0, 1.0), 1.0, 20)
        err = absolute_error(float(res.y[-1]), exact_e)
        print(
            f"{name:5s}: y(1)={float(res.y[-1]):.12f}  err={err:.3e}  "
            f"steps={res.steps_taken}  evals={res.function_evaluations}"
        )

    print("\n=== Scalar IVP 2: Logistic y' = y*(1 - y), y(0) = 0.5 on [0, 2] ===")
    exact_log = 1.0 / (1.0 + math.exp(-2.0))
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        res = solver(lambda t, y: y * (1.0 - y), (0.0, 2.0), 0.5, 40)
        err = absolute_error(float(res.y[-1]), exact_log)
        print(
            f"{name:5s}: y(2)={float(res.y[-1]):.12f}  err={err:.3e}  "
            f"evals={res.function_evaluations}"
        )


if __name__ == "__main__":
    main()
