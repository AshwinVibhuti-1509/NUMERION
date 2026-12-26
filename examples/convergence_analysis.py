"""NUMERION M01 Example: Empirical Convergence-Order Analysis.

Measures empirical convergence rates for composite trapezoidal (expected O(h^2))
and composite Simpson's 1/3 (expected O(h^4)) on f(x) = exp(x) over [0, 1].
"""

from __future__ import annotations

import math

from numerion import absolute_error, estimate_convergence_order, simpson, trapezoidal


def main() -> None:
    exact = math.e - 1.0
    ns = [8, 16, 32, 64, 128]
    hs = [1.0 / n for n in ns]

    err_t = [absolute_error(trapezoidal(math.exp, 0.0, 1.0, n).value, exact) for n in ns]
    err_s = [absolute_error(simpson(math.exp, 0.0, 1.0, n).value, exact) for n in ns]

    orders_t = estimate_convergence_order(hs, err_t)
    orders_s = estimate_convergence_order(hs, err_s)

    print("=== NUMERION M01 Empirical Convergence Order: integral_0^1 exp(x) dx ===")
    print("Trapezoidal errors:", [f"{e:.3e}" for e in err_t])
    print("Trapezoidal orders:", [f"{p:.4f}" if p is not None else "None" for p in orders_t])
    print("Simpson errors:    ", [f"{e:.3e}" for e in err_s])
    print("Simpson orders:    ", [f"{p:.4f}" if p is not None else "None" for p in orders_s])


if __name__ == "__main__":
    main()
