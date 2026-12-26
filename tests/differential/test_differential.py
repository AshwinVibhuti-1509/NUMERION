"""Differential verification tests against mpmath, scipy, and fractions.Fraction."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from numerion import (
    bisect,
    estimate_convergence_order,
    newton,
    secant,
    simpson,
    trapezoidal,
)

try:
    import mpmath

    HAS_MPMATH = True
except ImportError:  # pragma: no cover
    HAS_MPMATH = False

try:
    from scipy import integrate as sp_integrate
    from scipy import optimize as sp_optimize

    HAS_SCIPY = True
except ImportError:  # pragma: no cover
    HAS_SCIPY = False


class TestExactRationalDifferential(unittest.TestCase):
    def test_trapezoidal_and_simpson_vs_exact_fraction_polynomials(self) -> None:
        # Exact polynomial p(x) = 5x^3 - 3x^2 + 2x - 7 on [-1, 3]
        def exact_poly_integral(a: Fraction, b: Fraction) -> Fraction:
            def antideriv(x: Fraction) -> Fraction:
                return Fraction(5, 4) * x**4 - x**3 + x**2 - 7 * x

            return antideriv(b) - antideriv(a)

        exact = float(exact_poly_integral(Fraction(-1), Fraction(3)))
        f = lambda x: 5.0 * x**3 - 3.0 * x**2 + 2.0 * x - 7.0  # noqa: E731
        res_s = simpson(f, -1.0, 3.0, 4)
        self.assertAlmostEqual(res_s.value, exact, places=12)

        # Exact linear integral on [-3/2, 5/2]
        exact_lin = float(
            Fraction(7, 2) * Fraction(5, 2) ** 2 - Fraction(7, 2) * Fraction(-3, 2) ** 2
        )
        res_t = trapezoidal(lambda x: 7.0 * x, -1.5, 2.5, 8)
        self.assertAlmostEqual(res_t.value, exact_lin, places=13)


@unittest.skipUnless(HAS_MPMATH, "mpmath is not installed")
class TestMpmathDifferential(unittest.TestCase):
    def test_transcendental_root_cos_x_minus_x(self) -> None:
        mpmath.mp.dps = 50
        dottie = float(mpmath.findroot(lambda x: mpmath.cos(x) - x, mpmath.mpf("0.7")))

        f = lambda x: math.cos(x) - x  # noqa: E731
        df = lambda x: -math.sin(x) - 1.0  # noqa: E731

        rb = bisect(f, 0.0, 1.0, atol=1e-13, rtol=1e-13)
        rn = newton(f, df, 0.7, atol=1e-14, rtol=1e-14)
        rs = secant(f, 0.5, 1.0, atol=1e-14, rtol=1e-14)

        for res in (rb, rn, rs):
            self.assertTrue(res.converged)
            assert res.root is not None
            self.assertLess(abs(res.root - dottie), 1e-12)

    def test_quadrature_order_against_high_precision_mpmath(self) -> None:
        mpmath.mp.dps = 50
        exact = float(mpmath.quad(lambda x: mpmath.exp(x) * mpmath.sin(x), [0, mpmath.pi]))
        f = lambda x: math.exp(x) * math.sin(x)  # noqa: E731

        ns = [16, 32, 64, 128]
        hs = [math.pi / n for n in ns]
        err_t = [abs(exact - trapezoidal(f, 0.0, math.pi, n).value) for n in ns]
        err_s = [abs(exact - simpson(f, 0.0, math.pi, n).value) for n in ns]

        orders_t = estimate_convergence_order(hs, err_t)
        orders_s = estimate_convergence_order(hs, err_s)

        assert orders_t[-1] is not None and orders_s[-1] is not None
        self.assertAlmostEqual(orders_t[-1], 2.0, delta=0.05)
        self.assertAlmostEqual(orders_s[-1], 4.0, delta=0.05)


@unittest.skipUnless(HAS_SCIPY, "scipy is not installed")
class TestScipyDifferential(unittest.TestCase):
    def test_roots_match_scipy_optimize(self) -> None:
        f = lambda x: math.exp(-x) - x  # noqa: E731
        df = lambda x: -math.exp(-x) - 1.0  # noqa: E731
        ref = float(sp_optimize.brentq(f, 0.0, 1.0, xtol=1e-14, rtol=1e-14))

        rb = bisect(f, 0.0, 1.0, atol=1e-13, rtol=1e-13)
        rn = newton(f, df, 0.5, atol=1e-14, rtol=1e-14)
        rs = secant(f, 0.0, 1.0, atol=1e-14, rtol=1e-14)

        for res in (rb, rn, rs):
            self.assertTrue(res.converged)
            assert res.root is not None
            self.assertLess(abs(res.root - ref), 1e-12)

    def test_quadrature_matches_scipy_quad(self) -> None:
        f = lambda x: 1.0 / (1.0 + x * x)  # noqa: E731
        ref, _ = sp_integrate.quad(f, 0.0, 1.0, epsabs=1e-14, epsrel=1e-14)
        res_t = trapezoidal(f, 0.0, 1.0, 1000)
        res_s = simpson(f, 0.0, 1.0, 100)
        self.assertLess(abs(res_t.value - ref), 1e-6)
        self.assertLess(abs(res_s.value - ref), 1e-11)


if __name__ == "__main__":
    unittest.main()
