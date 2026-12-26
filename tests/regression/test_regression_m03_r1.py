"""Regression tests for NUMERION-M03-R1 (NU-D039, NU-D040, NU-D041)."""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

import numpy as np

from numerion import (
    NumerionNumericalError,
    NumerionValidationError,
    ODETerminationReason,
    euler,
    rk2,
    rk4,
)

_HAS_WIDER_LONGDOUBLE = np.finfo(np.longdouble).minexp < np.finfo(np.float64).minexp


class TestM03R1NUD039FalseZeroCancellation(unittest.TestCase):
    """NU-D039: False exact-zero acceptance in balanced arithmetic."""

    def test_counterexample_a_and_b_scalar_and_vector_euler(self) -> None:
        u = math.ulp(0.0)
        a = 2.0**-970
        eps = 2.0**-52
        h = 1.0 + eps
        k = a * (1.0 - eps)
        # Exact Fraction reference from actual binary64 inputs
        self.assertEqual(Fraction(-a) + Fraction(h) * Fraction(k), -Fraction(u))

        # Scalar forward-time
        r_s = euler(lambda t, y: k if t == 0.0 else 1e308 * y, (0.0, 2.0 * h), -a, 2)
        self.assertEqual(float(r_s.y[1]), -u)
        self.assertNotEqual(float(r_s.y[2]), 0.0)
        self.assertEqual(r_s.function_evaluations, 2)

        # Length-1 vector forward-time
        r_v = euler(
            lambda t, y: np.array([k]) if t == 0.0 else np.array([1e308 * y[0]]),
            (0.0, 2.0 * h),
            [-a],
            2,
        )
        self.assertEqual(r_v.y.shape, (3, 1))
        self.assertEqual(float(r_v.y[1, 0]), -u)
        self.assertEqual(float(r_v.y[2, 0]), float(r_s.y[2]))

        # Backward-time equivalent (negative step -h with -k)
        r_b = euler(lambda t, y: -k if t == 2.0 * h else 0.0, (2.0 * h, 0.0), -a, 2)
        self.assertEqual(float(r_b.y[1]), -u)

    def test_counterexample_c_rk2_and_rk4_midpoint_stage_state(self) -> None:
        u = math.ulp(0.0)
        a = 2.0**-970
        eps = 2.0**-52
        h = 1.0 + eps
        k = a * (1.0 - eps)

        for solver in (rk2, rk4):
            seen_s: list[float] = []

            def f_s(t: float, y: float, _seen: list[float] = seen_s) -> float:
                _seen.append(y)
                return k if t == 0.0 else 0.0

            solver(f_s, (0.0, 2.0 * h), -a, 1)
            self.assertEqual(seen_s[1], -u)

            seen_v: list[float] = []

            def f_v(t: float, y: np.ndarray, _seen: list[float] = seen_v) -> np.ndarray:
                _seen.append(float(y[0]))
                return np.array([k]) if t == 0.0 else np.array([0.0])

            solver(f_v, (0.0, 2.0 * h), [-a], 1)
            self.assertEqual(seen_v[1], -u)

    def test_ordinary_exact_zero_cancellation_preserved(self) -> None:
        r = euler(lambda t, y: -1.0, (0.0, 2.0), 1.0, 2)
        self.assertTrue(r.success)
        self.assertEqual(float(r.y[1]), 0.0)
        self.assertEqual(float(r.y[2]), -1.0)


class TestM03R1NUD040RK4WeightedAccumulation(unittest.TestCase):
    """NU-D040: RK4 weighted derivative accumulation and original-operand boundary check."""

    def test_counterexample_a_cancellation_sensitive_weighted_sum(self) -> None:
        # Scalar & vector: k1=1e100, k2=1, k3=1, k4=-1e100 => exact recurrence = 2/3
        calls_s = 0

        def f_s(t: float, y: float) -> float:
            nonlocal calls_s
            calls_s += 1
            return 1e100 * (1.0 - 2.0 * t) + 1.0

        r_s = rk4(f_s, (0.0, 1.0), 0.0, 1)
        self.assertEqual(calls_s, 4)
        self.assertEqual(r_s.function_evaluations, 4)
        self.assertTrue(math.isclose(float(r_s.y[-1]), 2.0 / 3.0, rel_tol=1e-15))

        calls_v = 0

        def f_v(t: float, y: np.ndarray) -> np.ndarray:
            nonlocal calls_v
            calls_v += 1
            return np.array([1e100 * (1.0 - 2.0 * t) + 1.0, 2.0], dtype=np.float64)

        r_v = rk4(f_v, (0.0, 1.0), [0.0, 0.0], 1)
        self.assertEqual(calls_v, 4)
        self.assertTrue(math.isclose(float(r_v.y[-1, 0]), 2.0 / 3.0, rel_tol=1e-15))
        self.assertTrue(math.isclose(float(r_v.y[-1, 1]), 2.0, rel_tol=1e-15))

    def test_overflowing_weighted_sum_terms_recover_small_remainder(self) -> None:
        # k1 = 1e308, k2 = 1.0, k3 = 1.0, k4 = -1e308 -> exact (4)/6 = 2/3
        seq = [1e308, 1.0, 1.0, -1e308]
        idx = [0]

        def f_ov(t: float, y: float) -> float:
            v = seq[idx[0]]
            idx[0] += 1
            return v

        r = rk4(f_ov, (0.0, 1.0), 0.0, 1)
        self.assertTrue(r.success)
        self.assertEqual(r.function_evaluations, 4)
        self.assertTrue(math.isclose(float(r.y[-1]), 2.0 / 3.0, rel_tol=1e-15))

        # Backward time (negative signed step)
        idx[0] = 0
        r_neg = rk4(f_ov, (1.0, 0.0), 0.0, 1)
        self.assertTrue(math.isclose(float(r_neg.y[-1]), -2.0 / 3.0, rel_tol=1e-15))

    def test_counterexample_b_unrepresentable_boundary_intermediate_rejected(self) -> None:
        p = sys.float_info.min
        u = math.ulp(0.0)
        k_vals = [p, p, p, p - u, 0.0, 0.0, 0.0, 0.0]

        # Scalar
        idx = [0]

        def f_s(t: float, y: float) -> float:
            v = k_vals[idx[0]]
            idx[0] += 1
            return v

        with self.assertRaises(NumerionNumericalError):
            rk4(f_s, (0.0, 2.0), -p, 2)
        self.assertEqual(idx[0], 4)

        # Length-1 vector
        idx[0] = 0

        def f_v(t: float, y: np.ndarray) -> np.ndarray:
            v = k_vals[idx[0]]
            idx[0] += 1
            return np.array([v], dtype=np.float64)

        with self.assertRaises(NumerionNumericalError):
            rk4(f_v, (0.0, 2.0), [-p], 2)
        self.assertEqual(idx[0], 4)

    def test_exact_weighted_zero_cancellation_preserved(self) -> None:
        p = sys.float_info.min
        k_vals = [p, p, p, p, 0.0, 0.0, 0.0, 0.0]
        idx = [0]

        def f_exact_zero(t: float, y: float) -> float:
            v = k_vals[idx[0]]
            idx[0] += 1
            return v

        r = rk4(f_exact_zero, (0.0, 2.0), -p, 2)
        self.assertTrue(r.success)
        self.assertEqual(float(r.y[1]), 0.0)
        self.assertEqual(float(r.y[2]), 0.0)


class TestM03R1NUD041ConversionIntegrity(unittest.TestCase):
    """NU-D041: Wider conversion underflow/boundary loss and distinct endpoint collapse."""

    def test_fraction_and_decimal_underflow_and_boundary_inexact_rejected(self) -> None:
        # Derivative underflow to zero
        with self.assertRaises(NumerionNumericalError):
            euler(lambda t, y: Fraction(1, 10**400), (0.0, 1e308), 0.0, 1)
        with self.assertRaises(NumerionNumericalError):
            euler(lambda t, y: [Fraction(1, 10**400)], (0.0, 1e308), [0.0], 1)
        # Initial state underflow to zero
        with self.assertRaises(NumerionNumericalError):
            euler(lambda t, y: 0.0, (0.0, 1.0), Fraction(1, 10**400), 1)
        # Inexact subnormal Fraction at/below DBL_MIN
        u = math.ulp(0.0)
        inexact_sub = Fraction(u) + Fraction(u) / 3
        with self.assertRaises(NumerionNumericalError):
            euler(lambda t, y: inexact_sub, (0.0, 1.0), 0.0, 1)
        # Exact subnormal Fraction and exact zero preserved
        r_ex = euler(lambda t, y: Fraction(u), (0.0, 1.0), Fraction(0), 1)
        self.assertEqual(float(r_ex.y[-1]), u)

    @unittest.skipUnless(_HAS_WIDER_LONGDOUBLE, "Platform np.longdouble has binary64 range")
    def test_wider_longdouble_scalar_and_vector_underflow_rejected(self) -> None:
        k_ld = np.longdouble("1e-400")
        with self.assertRaises(NumerionNumericalError):
            euler(lambda t, y: k_ld, (0.0, 1e308), 0.0, 1)
        with self.assertRaises(NumerionNumericalError):
            euler(
                lambda t, y: np.array([k_ld], dtype=np.longdouble),
                (0.0, 1e308),
                [0.0],
                1,
            )
        # Genuine zero longdouble preserved
        r0 = euler(lambda t, y: np.longdouble("0.0"), (0.0, 1.0), 0.0, 1)
        self.assertTrue(r0.success)
        self.assertEqual(float(r0.y[-1]), 0.0)

    def test_distinct_endpoint_conversion_collapse_rejected(self) -> None:
        called = False

        def f_never(t: float, y: float) -> float:
            nonlocal called
            called = True
            return 1.0

        for span in ((2**53, 2**53 + 1), (2**53 + 1, 2**53)):
            with self.assertRaises(NumerionNumericalError):
                euler(f_never, span, 0.0, 1)
            self.assertFalse(called)

        # Genuine equal large integer endpoints succeed with ZERO_LENGTH_INTERVAL
        r_eq = euler(f_never, (2**53, 2**53), 0.0, 1)
        self.assertTrue(r_eq.success)
        self.assertEqual(r_eq.termination_reason, ODETerminationReason.ZERO_LENGTH_INTERVAL)
        self.assertFalse(called)

        # Invalid n_steps still fails with NumerionValidationError on genuine equal endpoints
        with self.assertRaises(NumerionValidationError):
            euler(f_never, (2**53, 2**53), 0.0, 0)

        # Caller NumPy errstate preserved
        old_err = np.seterr(all="raise")
        try:
            r_ok = rk4(lambda t, y: 1e100 * (1.0 - 2.0 * t) + 1.0, (0.0, 1.0), 0.0, 1)
            self.assertTrue(math.isclose(float(r_ok.y[-1]), 2.0 / 3.0, rel_tol=1e-15))
            self.assertEqual(
                np.geterr(),
                {"divide": "raise", "over": "raise", "under": "raise", "invalid": "raise"},
            )
        finally:
            np.seterr(**old_err)


if __name__ == "__main__":
    unittest.main()
