"""Example: Coupled 2D harmonic oscillator and long-time energy drift across explicit methods."""

from __future__ import annotations

import math

import numpy as np

from numerion import euler, rk2, rk4


def oscillator_rhs(t: float, y: np.ndarray) -> np.ndarray:
    """Right-hand side for u' = v, v' = -u (conserved energy E = 0.5*(u^2 + v^2))."""
    del t
    return np.array([y[1], -y[0]], dtype=np.float64)


def main() -> None:
    """Integrate the harmonic oscillator over 5 full periods [0, 10*pi]."""
    t_end = 10.0 * math.pi
    y0 = np.array([1.0, 0.0], dtype=np.float64)
    n_steps = 500
    e0 = 0.5 * float(y0[0] ** 2 + y0[1] ** 2)

    print(f"=== Harmonic Oscillator on [0, 10*pi], N={n_steps} (E0={e0:.6f}) ===")
    for name, solver in [("euler", euler), ("rk2", rk2), ("rk4", rk4)]:
        res = solver(oscillator_rhs, (0.0, t_end), y0, n_steps)
        u_end, v_end = float(res.y[-1, 0]), float(res.y[-1, 1])
        e_end = 0.5 * (u_end * u_end + v_end * v_end)
        print(
            f"{name:5s}: end=({u_end:+.6f}, {v_end:+.6f})  "
            f"E_end={e_end:.6f}  drift={e_end - e0:+.3e}"
        )


if __name__ == "__main__":
    main()
