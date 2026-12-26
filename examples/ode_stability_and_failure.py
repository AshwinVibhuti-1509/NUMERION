"""Example: Explicit stability boundaries and clean valid-prefix blowup termination."""

from __future__ import annotations

from numerion import euler, rk4


def main() -> None:
    """Demonstrate Dahlquist stability thresholds and finite-time blowup prefix handling."""
    print("=== Dahlquist Test y' = -20*y, y(0) = 1 (Euler boundary |h*lambda| <= 2) ===")
    for n_steps in (8, 10, 20):
        res = euler(lambda t, y: -20.0 * y, (0.0, 1.0), 1.0, n_steps)
        z = -20.0 * res.step_size
        print(
            f"Euler N={n_steps:2d} (z={z:+.2f}): y(1)={float(res.y[-1]):+.6e}  "
            f"success={res.success}"
        )

    print("\n=== Finite-Time Blowup y' = y^2, y(0) = 1 on [0, 1.5] (blowup at t=1) ===")
    res_blow = rk4(lambda t, y: y * y, (0.0, 1.5), 1.0, 150)
    print(
        f"RK4 success={res_blow.success}  reason={res_blow.termination_reason.value}  "
        f"steps_taken={res_blow.steps_taken}  evals={res_blow.function_evaluations}  "
        f"last_valid=(t={float(res_blow.t[-1]):.4f}, y={float(res_blow.y[-1]):.4e})"
    )


if __name__ == "__main__":
    main()
