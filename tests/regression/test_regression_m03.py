"""Adversarial extreme-arithmetic and time-grid regression tests for NUMERION-M03."""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

import numpy as np

from numerion import (
    NumerionNumericalError,
    ODETerminationReason,
    euler,
    rk2,
    rk4,
)

_U = math.ulp(0.0)
_P = sys.float_info.min
_M = math.nextafter(1.0, 0.0)


class TestM03ExtremeArithmeticCases(unittest.TestCase):
    """Section 24: Mandatory extreme floating-point arithmetic Cases A through F."""

    def test_case_a_rk4_premature_step_weight_underflow_forward_and_reversed(self) -> None:
        exact_fwd = float(Fraction(2.0 * _U) * Fraction(1e300))
        exact_rev = float(Fraction(-2.0 * _U) * Fraction(1e300))

        for fn in (euler, rk2, rk4):
            r_fwd = fn(lambda t, y: 1e300, (0.0, 2.0 * _U), 0.0, 1)
            self.assertTrue(r_fwd.success)
            self.assertAlmostEqual(float(r_fwd.y[-1]), exact_fwd, delta=1e-37)

            r_rev = fn(lambda t, y: 1e300, (2.0 * _U, 0.0), 0.0, 1)
            self.assertTrue(r_rev.success)
            self.assertAlmostEqual(float(r_rev.y[-1]), exact_rev, delta=1e-37)

    def test_case_b_rk4_weighted_derivative_overflow(self) -> None:
        exact = float(Fraction(1e-308) * Fraction(1e308))
        for fn, expected_evals in [(euler, 1), (rk2, 2), (rk4, 4)]:
            res = fn(lambda t, y: 1e308, (0.0, 1e-308), 0.0, 1)
            self.assertTrue(res.success)
            self.assertEqual(res.function_evaluations, expected_evals)
            self.assertAlmostEqual(float(res.y[-1]), exact, delta=1e-14)

    def test_case_c_intermediate_product_overflow_before_cancellation(self) -> None:
        exact = float(Fraction(-1e308) + Fraction(2.0) * Fraction(1e308))
        for fn in (euler, rk2, rk4):
            res = fn(lambda t, y: 1e308, (0.0, 2.0), -1e308, 1)
            self.assertTrue(res.success)
            self.assertEqual(res.termination_reason, ODETerminationReason.COMPLETED)
            self.assertEqual(float(res.y[-1]), exact)

    def test_case_d_consequential_midpoint_state_underflow_rejected(self) -> None:
        for fn in (rk2, rk4):
            with self.assertRaises(NumerionNumericalError):
                fn(lambda t, y: _U + 1e308 * y, (0.0, 1.0), 0.0, 1)

    def test_case_e_cross_step_state_information_loss_rejected(self) -> None:
        for fn in (euler, rk2, rk4):
            with self.assertRaises(NumerionNumericalError):
                fn(lambda t, y: _U, (0.0, 1.0), 0.0, 2)

    def test_case_f_normal_subnormal_boundary_and_exact_preservation(self) -> None:
        # Inexact boundary rounding (m * p rounds up to p) rejected when consumed
        for fn in (rk2, rk4):
            with self.assertRaises(NumerionNumericalError):
                fn(lambda t, y: 2.0 * _P, (0.0, _M), 0.0, 1)
        # Negative operands
        with self.assertRaises(NumerionNumericalError):
            rk2(lambda t, y: -2.0 * _P, (0.0, _M), 0.0, 1)

        # Exact smallest-normal step preserved
        for fn in (euler, rk2, rk4):
            r = fn(lambda t, y: 2.0 * _P, (0.0, 1.0), 0.0, 2)
            self.assertTrue(r.success)
            self.assertEqual(float(r.y[1]), _P)
            self.assertEqual(float(r.y[2]), 2.0 * _P)

        # DEV-M03-01 regression: exact subnormal multi-step RK4 with nonzero y0
        s = 2.0**-1040
        r_sub = rk4(lambda t, y: s, (0.0, 2.0), s, 2)
        self.assertTrue(r_sub.success)
        self.assertEqual(float(r_sub.y[1]), 2.0 * s)
        self.assertEqual(float(r_sub.y[2]), 3.0 * s)

    def test_mixed_scale_vector_and_errstate_preservation(self) -> None:
        with np.errstate(all="raise"):
            before = np.geterr()
            res = rk4(
                lambda t, y: np.array([1e308, 1.0], dtype=np.float64),
                (0.0, 1e-308),
                np.array([0.0, 2.0], dtype=np.float64),
                1,
            )
            self.assertTrue(res.success)
            self.assertAlmostEqual(float(res.y[-1, 0]), 1.0, places=14)
            self.assertEqual(float(res.y[-1, 1]), 2.0)
            self.assertEqual(np.geterr(), before)

            with self.assertRaises(NumerionNumericalError):
                rk2(lambda t, y: _U + 1e308 * y, (0.0, 1.0), 0.0, 1)
            self.assertEqual(np.geterr(), before)


class TestM03TimeGridRegressions(unittest.TestCase):
    """Section 30: Mandatory time-grid distortion, collapse, and midpoint regressions."""

    def test_mandatory_grid_rejections_do_not_call_callback(self) -> None:
        called = False

        def f_guard(t: float, y: float) -> float:
            nonlocal called
            called = True
            return 0.0

        nxt = math.nextafter(1.0, math.inf)
        rejected_cases = [
            (euler, (1.0, nxt), 2),
            (euler, (nxt, 1.0), 2),
            (rk2, (1.0, nxt), 1),
            (rk4, (nxt, 1.0), 1),
            (euler, (1e16, 1e16 + 6.0), 2),
            (euler, (1e16 + 6.0, 1e16), 2),
            (euler, (0.0, 3.0 * _U), 2),
            (euler, (3.0 * _U, 0.0), 2),
            (euler, (0.0, 1001.0 * _U), 2),
            (euler, (1001.0 * _U, 0.0), 2),
            (rk2, (0.0, 3.0 * _U), 1),
            (rk4, (0.0, _U), 1),
        ]
        for fn, span, n in rejected_cases:
            with self.assertRaises(NumerionNumericalError):
                fn(f_guard, span, 0.0, n)
            self.assertFalse(called, f"Callback invoked on rejected grid {span}, n={n}")

    def test_valid_extreme_and_adjacent_grids(self) -> None:
        # Adjacent floats valid for 1-step Euler, rejected for RK2/RK4
        nxt = math.nextafter(1.0, math.inf)
        r_adj = euler(lambda t, y: 0.0, (1.0, nxt), 2.0, 1)
        self.assertTrue(r_adj.success)
        self.assertEqual(float(r_adj.t[0]), 1.0)
        self.assertEqual(float(r_adj.t[1]), nxt)

        # Overflow-safe opposite-sign extreme span (-1.5e308, 1.5e308) with n=4
        r_big = rk4(lambda t, y: 0.0, (-1.5e308, 1.5e308), 1.0, 4)
        self.assertTrue(r_big.success)
        self.assertEqual(float(r_big.t[0]), -1.5e308)
        self.assertEqual(float(r_big.t[-1]), 1.5e308)

        # Reversed overflow-safe span
        r_big_rev = rk4(lambda t, y: 0.0, (1.5e308, -1.5e308), 1.0, 4)
        self.assertTrue(r_big_rev.success)
        self.assertLess(r_big_rev.step_size, 0.0)


if __name__ == "__main__":
    unittest.main()
