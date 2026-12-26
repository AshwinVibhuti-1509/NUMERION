"""Differential, convergence-order, and stability-polynomial verification for numerion.ode."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

import mpmath as mp
import numpy as np
from scipy.integrate import solve_ivp

from numerion import estimate_convergence_order, euler, rk2, rk4


def _ref_rk4_scalar(f, t0: float, t1: float, y0: float, n: int) -> float:
    """Independent minimal educational RK4 reference implementation."""
    h = (t1 - t0) / n
    t = t0
    y = y0
    for _ in range(n):
        k1 = f(t, y)
        k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(t + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    return y


class TestDifferentialM03(unittest.TestCase):
    """Sections 26, 32, 33: Discretization oracles, recurrence oracles, convergence, stability."""

    def test_exact_fraction_one_step_oracle(self) -> None:
        # y' = t + 2*y, y(0) = 1, h = 1/4
        h = Fraction(1, 4)
        t0, y0 = Fraction(0), Fraction(1)
        f_ex = lambda t, y: t + 2 * y  # noqa: E731
        f_fl = lambda t, y: t + 2.0 * y  # noqa: E731

        k1 = f_ex(t0, y0)
        y_euler_ex = y0 + h * k1
        k2_rk2 = f_ex(t0 + h / 2, y0 + (h / 2) * k1)
        y_rk2_ex = y0 + h * k2_rk2

        k2 = f_ex(t0 + h / 2, y0 + (h / 2) * k1)
        k3 = f_ex(t0 + h / 2, y0 + (h / 2) * k2)
        k4 = f_ex(t0 + h, y0 + h * k3)
        y_rk4_ex = y0 + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

        self.assertAlmostEqual(
            float(euler(f_fl, (0.0, 0.25), 1.0, 1).y[-1]), float(y_euler_ex), places=15
        )
        self.assertAlmostEqual(
            float(rk2(f_fl, (0.0, 0.25), 1.0, 1).y[-1]), float(y_rk2_ex), places=15
        )
        self.assertAlmostEqual(
            float(rk4(f_fl, (0.0, 0.25), 1.0, 1).y[-1]), float(y_rk4_ex), places=15
        )

    def test_recurrence_oracle_vs_discretization_oracle(self) -> None:
        # Non-autonomous coupled system compared against both tight solve_ivp & independent RK4
        def f_vec(t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1] + math.sin(t), -y[0] - 0.2 * y[1]], dtype=np.float64)

        sol = solve_ivp(f_vec, (0.0, 2.0), [1.0, 0.0], rtol=1e-12, atol=1e-14)
        r4 = rk4(f_vec, (0.0, 2.0), [1.0, 0.0], 200)
        np.testing.assert_allclose(r4.y[-1], sol.y[:, -1], atol=1e-9)

        # Reversed interval differential check against solve_ivp
        sol_rev = solve_ivp(f_vec, (2.0, 0.0), sol.y[:, -1], rtol=1e-12, atol=1e-14)
        r4_rev = rk4(f_vec, (2.0, 0.0), sol.y[:, -1], 200)
        np.testing.assert_allclose(r4_rev.y[-1], sol_rev.y[:, -1], atol=1e-9)

        # Direct recurrence match against independent RK4 scalar implementation
        f_s = lambda t, y: math.cos(t) - 0.5 * y  # noqa: E731
        ref_val = _ref_rk4_scalar(f_s, 0.0, 2.0, 1.0, 32)
        prod_val = float(rk4(f_s, (0.0, 2.0), 1.0, 32).y[-1])
        self.assertAlmostEqual(prod_val, ref_val, places=14)

    def test_empirical_global_convergence_orders_scalar_and_vector(self) -> None:
        mp.mp.dps = 50
        exact_exp = float(mp.exp(1))
        steps = [20, 40, 80, 160]
        hs = [1.0 / n for n in steps]

        for fn, expected_order in [(euler, 1.0), (rk2, 2.0), (rk4, 4.0)]:
            errs = [
                abs(float(fn(lambda t, y: y, (0.0, 1.0), 1.0, n).y[-1]) - exact_exp) for n in steps
            ]
            orders = estimate_convergence_order(hs, errs)
            self.assertIsNotNone(orders[-1])
            self.assertAlmostEqual(orders[-1], expected_order, delta=0.1)

        # Coupled harmonic oscillator u'=v, v'=-u on [0, 1]
        exact_osc = np.array([math.cos(1.0), -math.sin(1.0)])
        f_osc = lambda t, y: np.array([y[1], -y[0]], dtype=np.float64)  # noqa: E731
        for fn, expected_order in [(euler, 1.0), (rk2, 2.0), (rk4, 4.0)]:
            errs_v = [
                float(
                    np.linalg.norm(
                        fn(f_osc, (0.0, 1.0), [1.0, 0.0], n).y[-1] - exact_osc,
                        ord=np.inf,
                    )
                )
                for n in steps
            ]
            orders_v = estimate_convergence_order(hs, errs_v)
            self.assertIsNotNone(orders_v[-1])
            self.assertAlmostEqual(orders_v[-1], expected_order, delta=0.1)

    def test_scalar_absolute_stability_polynomials(self) -> None:
        # y' = -20*y, y(0) = 1
        lam = -20.0
        # Euler and RK2 at z = -2 (h = 0.1 -> n=10 on [0, 1]): |R(-2)| = 1
        r_e = euler(lambda t, y: lam * y, (0.0, 1.0), 1.0, 10)
        r_2 = rk2(lambda t, y: lam * y, (0.0, 1.0), 1.0, 10)
        self.assertAlmostEqual(abs(float(r_e.y[-1])), 1.0, places=12)
        self.assertAlmostEqual(abs(float(r_2.y[-1])), 1.0, places=12)

        # Stability != accuracy: Euler at z = -1 (lam=-1, h=1) gives 0.0 vs exp(-1)
        r_acc = euler(lambda t, y: -y, (0.0, 1.0), 1.0, 1)
        self.assertEqual(float(r_acc.y[-1]), 0.0)
        self.assertGreater(abs(float(r_acc.y[-1]) - math.exp(-1.0)), 0.3)

        # RK4 negative real stability boundary z* ~ -2.7852935634
        # Decay at z = -2.70 (h = 0.135 -> T=1.35, n=10); amplification at z = -2.90 (T=1.45, n=10)
        r4_decay = rk4(lambda t, y: lam * y, (0.0, 1.35), 1.0, 10)
        r4_amp = rk4(lambda t, y: lam * y, (0.0, 1.45), 1.0, 10)
        self.assertLess(abs(float(r4_decay.y[-1])), 1.0)
        self.assertGreater(abs(float(r4_amp.y[-1])), 1.0)


if __name__ == "__main__":
    unittest.main()
