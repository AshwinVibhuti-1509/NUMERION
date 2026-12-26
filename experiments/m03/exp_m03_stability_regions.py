"""Generate M03 stability-region and convergence/energy-drift figures via Matplotlib."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from numerion import euler, rk2, rk4


def generate_figures() -> list[Path]:
    """Create stability_regions_m03.png and convergence_and_energy_m03.png."""
    out_dir = Path(__file__).resolve().parent
    created: list[Path] = []

    # Figure 1: Complex-plane absolute stability regions |R(z)| <= 1
    x = np.linspace(-3.5, 1.0, 600)
    y = np.linspace(-3.2, 3.2, 600)
    xx, yy = np.meshgrid(x, y)
    z = xx + 1j * yy

    r_euler = np.abs(1.0 + z)
    r_rk2 = np.abs(1.0 + z + 0.5 * z**2)
    r_rk4 = np.abs(1.0 + z + 0.5 * z**2 + (z**3) / 6.0 + (z**4) / 24.0)

    fig, ax = plt.subplots(figsize=(7.5, 6.0), dpi=150)
    ax.axhline(0.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.axvline(0.0, color="#888888", linewidth=0.8, linestyle="--")
    ax.contourf(xx, yy, r_rk4, levels=[0.0, 1.0], colors=["#d0e1f9"], alpha=0.7)
    ax.contourf(xx, yy, r_rk2, levels=[0.0, 1.0], colors=["#a8d5ba"], alpha=0.7)
    ax.contourf(xx, yy, r_euler, levels=[0.0, 1.0], colors=["#f4b6c2"], alpha=0.75)

    c4 = ax.contour(xx, yy, r_rk4, levels=[1.0], colors=["#1f4e79"], linewidths=2.0)
    c2 = ax.contour(xx, yy, r_rk2, levels=[1.0], colors=["#2e7d32"], linewidths=2.0)
    c1 = ax.contour(xx, yy, r_euler, levels=[1.0], colors=["#b71c1c"], linewidths=2.0)
    del c4, c2, c1

    ax.plot([], [], color="#b71c1c", linewidth=2.0, label="Euler (order 1, z* = -2.000)")
    ax.plot([], [], color="#2e7d32", linewidth=2.0, label="Midpoint RK2 (order 2, z* = -2.000)")
    ax.plot([], [], color="#1f4e79", linewidth=2.0, label="Classical RK4 (order 4, z* = -2.785)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-3.5, 1.0)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xlabel("Re(z) = Re(h * lambda)")
    ax.set_ylabel("Im(z) = Im(h * lambda)")
    ax.set_title("NUMERION M03: Explicit Runge-Kutta Absolute Stability Regions (|R(z)| <= 1)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    fig1_path = out_dir / "stability_regions_m03.png"
    fig.savefig(fig1_path)
    plt.close(fig)
    created.append(fig1_path)

    # Figure 2: Global convergence order & harmonic oscillator energy drift
    steps = [10, 20, 40, 80, 160]
    hs = np.array([1.0 / n for n in steps], dtype=np.float64)
    exact_e = math.e
    err_e = [abs(float(euler(lambda t, y: y, (0.0, 1.0), 1.0, n).y[-1]) - exact_e) for n in steps]
    err_2 = [abs(float(rk2(lambda t, y: y, (0.0, 1.0), 1.0, n).y[-1]) - exact_e) for n in steps]
    err_4 = [abs(float(rk4(lambda t, y: y, (0.0, 1.0), 1.0, n).y[-1]) - exact_e) for n in steps]

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)
    ax1.loglog(hs, err_e, "o-", color="#b71c1c", label="Euler (O(h))")
    ax1.loglog(hs, err_2, "s-", color="#2e7d32", label="Midpoint RK2 (O(h^2))")
    ax1.loglog(hs, err_4, "^-", color="#1f4e79", label="Classical RK4 (O(h^4))")
    ax1.set_xlabel("Step size h")
    ax1.set_ylabel("Global error |y_N - e| at t = 1")
    ax1.set_title("Global Convergence on y' = y")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend()

    def f_osc(t: float, y: np.ndarray) -> np.ndarray:
        del t
        return np.array([y[1], -y[0]], dtype=np.float64)

    t_end = 10.0 * math.pi
    for name, solver, color in [
        ("Euler", euler, "#b71c1c"),
        ("Midpoint RK2", rk2, "#2e7d32"),
        ("Classical RK4", rk4, "#1f4e79"),
    ]:
        res = solver(f_osc, (0.0, t_end), [1.0, 0.0], 500)
        energy = 0.5 * (res.y[:, 0] ** 2 + res.y[:, 1] ** 2)
        ax2.plot(res.t, energy - 0.5, color=color, label=name)
    ax2.axhline(0.0, color="#444444", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Time t")
    ax2.set_ylabel("Energy drift E(t) - E(0)")
    ax2.set_title("Harmonic Oscillator Energy Drift (N = 500)")
    ax2.grid(True, alpha=0.25)
    ax2.legend()

    fig2.tight_layout()
    fig2_path = out_dir / "convergence_and_energy_m03.png"
    fig2.savefig(fig2_path)
    plt.close(fig2)
    created.append(fig2_path)
    return created


def main() -> None:
    """Generate and report M03 Matplotlib figures."""
    for path in generate_figures():
        print(f"Wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
