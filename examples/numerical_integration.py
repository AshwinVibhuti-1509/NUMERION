"""NUMERION M01 Example: Composite Numerical Integration (Trapezoidal & Simpson's 1/3).

Integrates f(x) = sin(x) over [0, pi] (exact value = 2.0) and demonstrates
reversed-bounds sign antisymmetry and signed error (exact - estimate).
"""

from __future__ import annotations

import math

from numerion import absolute_error, simpson, trapezoidal


def main() -> None:
    exact = 2.0
    print("=== NUMERION M01 Quadrature: integral_0^pi sin(x) dx (exact = 2.0) ===")
    for n in (4, 8, 16, 32, 64):
        rt = trapezoidal(math.sin, 0.0, math.pi, n)
        rs = simpson(math.sin, 0.0, math.pi, n)
        et = absolute_error(rt.value, exact)
        es = absolute_error(rs.value, exact)
        print(
            f"n={n:3d} | h={rt.step_size:.6f} "
            f"| trap={rt.value:.12f} (|err|={et:.3e}) "
            f"| simp={rs.value:.12f} (|err|={es:.3e})"
        )

    rev = simpson(math.sin, math.pi, 0.0, 32)
    print(f"\nReversed bounds [pi, 0] (n=32): value={rev.value:.12f}, h={rev.step_size:.6f}")


if __name__ == "__main__":
    main()
