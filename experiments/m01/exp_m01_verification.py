"""NUMERION M01 Reproducible Verification Experiments.

Demonstrates:
1. Bisection candidate-specific enclosure vs bracket half-width at midpoint stagnation.
2. Newton quadratic vs secant superlinear convergence rates on f(x) = x^3 - 2x - 5.
3. Composite trapezoidal O(h^2) vs Simpson's 1/3 O(h^4) asymptotic convergence orders.
"""

from __future__ import annotations

import math

from numerion import (
    absolute_error,
    bisect,
    estimate_convergence_order,
    newton,
    secant,
    simpson,
    trapezoidal,
)


def main() -> None:
    print("=== Experiment 1: Bisection Stagnation Enclosure (NU-D012) ===")
    a = 1.0
    b = math.nextafter(a, math.inf)
    res_stag = bisect(lambda x: -1.0 if x <= a else 2.0, a, b, atol=0.75 * (b - a), rtol=0.0)
    print(
        f"a={a!r}, b={b!r} | half_width={res_stag.bracket_half_width:.6e} "
        f"| candidate_enclosure={res_stag.candidate_enclosure:.6e} "
        f"| status={res_stag.termination_reason.value}"
    )

    print("\n=== Experiment 2: Newton vs Secant on f(x) = x^3 - 2x - 5 ===")
    f = lambda x: x**3 - 2.0 * x - 5.0  # noqa: E731
    df = lambda x: 3.0 * x**2 - 2.0  # noqa: E731
    rn = newton(f, df, 2.0, atol=1e-14, rtol=1e-14, record_trace=True)
    rs = secant(f, 2.0, 3.0, atol=1e-14, rtol=1e-14, record_trace=True)
    print(
        f"Newton: root={rn.root:.15f}, iters={rn.iterations}, "
        f"f_evals={rn.function_evaluations}, df_evals={rn.derivative_evaluations}"
    )
    print(f"Secant: root={rs.root:.15f}, iters={rs.iterations}, f_evals={rs.function_evaluations}")

    print("\n=== Experiment 3: Quadrature Asymptotic Order on integral_0^pi sin(x) dx ===")
    ns = [8, 16, 32, 64, 128]
    hs = [math.pi / n for n in ns]
    et = [absolute_error(trapezoidal(math.sin, 0.0, math.pi, n).value, 2.0) for n in ns]
    es = [absolute_error(simpson(math.sin, 0.0, math.pi, n).value, 2.0) for n in ns]
    trap_orders = [round(p, 4) for p in estimate_convergence_order(hs, et) if p is not None]
    print("Trapezoidal empirical orders:", trap_orders)
    simp_orders = [round(p, 4) for p in estimate_convergence_order(hs, es) if p is not None]
    print("Simpson empirical orders:    ", simp_orders)


if __name__ == "__main__":
    main()
