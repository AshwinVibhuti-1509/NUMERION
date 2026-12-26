"""NUMERION M01 Example: Scalar Root Finding (Bisection, Newton-Raphson, Secant).

Compares convergence speed, evaluation counts, and termination diagnostics on
the transcendental equation f(x) = cos(x) - x = 0 (Dottie number ~0.7390851332).
"""

from __future__ import annotations

import math

from numerion import bisect, newton, secant


def main() -> None:
    f = lambda x: math.cos(x) - x  # noqa: E731
    df = lambda x: -math.sin(x) - 1.0  # noqa: E731

    res_b = bisect(f, 0.0, 1.0, atol=1e-12, rtol=1e-12, record_trace=True)
    res_n = newton(f, df, 0.7, atol=1e-12, rtol=1e-12, record_trace=True)
    res_s = secant(f, 0.5, 1.0, atol=1e-12, rtol=1e-12, record_trace=True)

    print("=== NUMERION M01 Root-Finding Comparison: f(x) = cos(x) - x ===")
    for name, res in (("Bisection", res_b), ("Newton-Raphson", res_n), ("Secant", res_s)):
        print(
            f"{name:15s} | root={res.root:.15f} | residual={res.residual:+.3e} "
            f"| iters={res.iterations:2d} | f_evals={res.function_evaluations:2d} "
            f"| df_evals={res.derivative_evaluations:2d} | status={res.termination_reason.value}"
        )
    print(f"Bisection final bracket: {res_b.bracket}, enclosure={res_b.candidate_enclosure:.3e}")


if __name__ == "__main__":
    main()
