"""Regression tests for NUMERION-M03-R2 findings NU-D044 and NU-D045."""

from __future__ import annotations

import math
import numbers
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


class _OpaqueReal(numbers.Real):
    """Minimal numbers.Real subclass without as_integer_ratio for ambiguity tests."""

    def __init__(self, val: float) -> None:
        self._val = float(val)

    def __float__(self) -> float:
        return self._val

    def __trunc__(self) -> int:
        return int(self._val)

    def __floor__(self) -> int:
        return math.floor(self._val)

    def __ceil__(self) -> int:
        return math.ceil(self._val)

    def __round__(self, ndigits: int | None = None) -> float:
        return round(self._val, ndigits)  # type: ignore[return-value]

    def __floordiv__(self, other: object) -> float:
        return NotImplemented

    def __rfloordiv__(self, other: object) -> float:
        return NotImplemented

    def __mod__(self, other: object) -> float:
        return NotImplemented

    def __rmod__(self, other: object) -> float:
        return NotImplemented

    def __lt__(self, other: object) -> bool:
        return self._val < float(other)  # type: ignore[arg-type]

    def __le__(self, other: object) -> bool:
        return self._val <= float(other)  # type: ignore[arg-type]

    def __eq__(self, other: object) -> bool:
        return self._val == float(other)  # type: ignore[arg-type]

    def __add__(self, other: object) -> float:
        return self._val + float(other)  # type: ignore[arg-type]

    def __radd__(self, other: object) -> float:
        return float(other) + self._val  # type: ignore[arg-type]

    def __neg__(self) -> float:
        return -self._val

    def __pos__(self) -> float:
        return +self._val

    def __mul__(self, other: object) -> float:
        return self._val * float(other)  # type: ignore[arg-type]

    def __rmul__(self, other: object) -> float:
        return float(other) * self._val  # type: ignore[arg-type]

    def __truediv__(self, other: object) -> float:
        return self._val / float(other)  # type: ignore[arg-type]

    def __rtruediv__(self, other: object) -> float:
        return float(other) / self._val  # type: ignore[arg-type]

    def __pow__(self, exponent: object) -> float:
        return self._val ** float(exponent)  # type: ignore[arg-type]

    def __rpow__(self, base: object) -> float:
        return float(base) ** self._val  # type: ignore[arg-type]

    def __abs__(self) -> float:
        return abs(self._val)


class TestRegressionM03R2NUD044(unittest.TestCase):
    """NU-D044: Unresolved wide-exponent RK4 cancellation must not return false 0.0."""

    def test_nu_d044_scalar_one_step_counterexample_and_fraction_ref(self) -> None:
        a = 2.0**300
        # Exact mathematical recurrence via Fraction outside production:
        exact = Fraction(-a) + (
            Fraction(2.0 * a) + 2 * Fraction(1.0) + 2 * Fraction(1.0) + Fraction(4.0 * a)
        ) / Fraction(6)
        self.assertEqual(exact, Fraction(2, 3))

        slopes = iter([2.0 * a, 1.0, 1.0, 4.0 * a])
        calls = 0

        def f(t: float, y: float) -> float:
            nonlocal calls
            del t, y
            calls += 1
            return next(slopes)

        with self.assertRaises(NumerionNumericalError):
            rk4(f, (0.0, 1.0), -a, 1)
        self.assertEqual(calls, 4)

    def test_nu_d044_multiple_wide_magnitudes_rejected(self) -> None:
        for a in (2.0**300, 1e100, 1e200, 2.0**500, 2.0**900):
            slopes = iter([2.0 * a, 1.0, 1.0, 4.0 * a])
            calls = 0

            def f(t: float, y: float, _it=slopes) -> float:
                nonlocal calls
                del t, y
                calls += 1
                return next(_it)

            with self.assertRaises(NumerionNumericalError, msg=f"Failed for a={a!r}"):
                rk4(f, (0.0, 1.0), -a, 1)
            self.assertEqual(calls, 4)

    def test_nu_d044_length_one_vector_rejected(self) -> None:
        a = 2.0**300
        slopes = iter([2.0 * a, 1.0, 1.0, 4.0 * a])
        calls = 0

        def f(t: float, y: np.ndarray) -> np.ndarray:
            nonlocal calls
            del t, y
            calls += 1
            return np.array([next(slopes)], dtype=np.float64)

        with self.assertRaises(NumerionNumericalError):
            rk4(f, (0.0, 1.0), [-a], 1)
        self.assertEqual(calls, 4)

    def test_nu_d044_consumed_intermediate_two_step_solve_rejected(self) -> None:
        a = 2.0**300
        slopes = iter([2.0 * a, 1.0, 1.0, 4.0 * a, 0.0, 0.0, 0.0, 0.0])
        calls = 0

        def f(t: float, y: float) -> float:
            nonlocal calls
            del t, y
            calls += 1
            return next(slopes)

        with self.assertRaises(NumerionNumericalError):
            rk4(f, (0.0, 2.0), -a, 2)
        self.assertEqual(calls, 4)

    def test_nu_d044_final_unconsumed_second_step_rejected(self) -> None:
        a = 2.0**300
        slopes = iter([0.0, 0.0, 0.0, 0.0, 2.0 * a, 1.0, 1.0, 4.0 * a])
        calls = 0

        def f(t: float, y: float) -> float:
            nonlocal calls
            del t, y
            calls += 1
            return next(slopes)

        with self.assertRaises(NumerionNumericalError):
            rk4(f, (0.0, 2.0), -a, 2)
        self.assertEqual(calls, 8)

    def test_nu_d044_negative_time_step_rejected(self) -> None:
        a = 2.0**300
        # dt = -1.0, y0 = +a => a + (-1)*(6*a + 4)/6 = -2/3 mathematically
        slopes = iter([2.0 * a, 1.0, 1.0, 4.0 * a])
        calls = 0

        def f(t: float, y: float) -> float:
            nonlocal calls
            del t, y
            calls += 1
            return next(slopes)

        with self.assertRaises(NumerionNumericalError):
            rk4(f, (1.0, 0.0), a, 1)
        self.assertEqual(calls, 4)

    def test_nu_d044_positive_y0_negative_slopes_rejected(self) -> None:
        a = 2.0**300
        slopes = iter([-2.0 * a, -1.0, -1.0, -4.0 * a])
        calls = 0

        def f(t: float, y: float) -> float:
            nonlocal calls
            del t, y
            calls += 1
            return next(slopes)

        with self.assertRaises(NumerionNumericalError):
            rk4(f, (0.0, 1.0), a, 1)
        self.assertEqual(calls, 4)

    def test_nu_d044_supported_exact_zero_cancellation_succeeds(self) -> None:
        a = 2.0**40
        exact = Fraction(-a) + (Fraction(2.0 * a) + Fraction(4.0 * a)) / Fraction(6)
        self.assertEqual(exact, Fraction(0))
        slopes = iter([2.0 * a, 0.0, 0.0, 4.0 * a])
        res = rk4(lambda t, y: next(slopes), (0.0, 1.0), -a, 1)
        self.assertTrue(res.success)
        self.assertEqual(float(res.y[-1]), 0.0)
        self.assertEqual(res.function_evaluations, 4)

    def test_nu_d044_preserves_original_nu_d040_two_thirds(self) -> None:
        calls = 0

        def f(t: float, y: float) -> float:
            nonlocal calls
            del y
            calls += 1
            return 1e100 * (1.0 - 2.0 * t) + 1.0

        res = rk4(f, (0.0, 1.0), 0.0, 1)
        self.assertTrue(res.success)
        self.assertAlmostEqual(float(res.y[-1]), 2.0 / 3.0, places=14)
        self.assertEqual(calls, 4)
        self.assertEqual(res.function_evaluations, 4)


class TestRegressionM03R2NUD045(unittest.TestCase):
    """NU-D045: Exact mixed-type endpoint comparison prevents silent collapse."""

    def test_nu_d045_three_supervisor_counterexamples_and_reversed(self) -> None:
        pairs = [
            (np.float64(2**53), 2**53 + 1),
            (float(2**53), np.int64(2**53 + 1)),
            (np.int64(2**53 + 1), np.float64(2**53)),
            (2**53 + 1, np.float64(2**53)),
            (np.int64(2**53 + 1), float(2**53)),
            (np.float64(2**53), np.int64(2**53 + 1)),
        ]
        for pair in pairs:
            for solver in (euler, rk2, rk4):
                calls = 0

                def f(t: float, y: float) -> float:
                    nonlocal calls
                    del t, y
                    calls += 1
                    return 0.0

                with self.assertRaises(NumerionNumericalError, msg=f"{solver.__name__} {pair!r}"):
                    solver(f, pair, 0.0, 1)
                self.assertEqual(calls, 0)

    def test_nu_d045_python_int_float_signed_unsigned_and_0d_arrays(self) -> None:
        pairs = [
            (float(2**53), 2**53 + 1),
            (2**53 + 1, float(2**53)),
            (np.float64(2**53), np.uint64(2**53 + 1)),
            (np.uint64(2**53 + 1), np.float64(2**53)),
            (np.array(np.float64(2**53)), np.array(np.int64(2**53 + 1))),
            (np.array(np.uint64(2**53 + 1)), np.array(float(2**53))),
        ]
        for pair in pairs:
            calls = 0

            def f(t: float, y: float) -> float:
                nonlocal calls
                del t, y
                calls += 1
                return 0.0

            with self.assertRaises(NumerionNumericalError, msg=f"Failed for {pair!r}"):
                euler(f, pair, 0.0, 1)
            self.assertEqual(calls, 0)

    def test_nu_d045_fraction_and_wider_numpy_float_endpoints(self) -> None:
        for pair in [
            (float(2**53), Fraction(2**53 + 1, 1)),
            (Fraction(1, 3), 1.0 / 3.0),
        ]:
            calls = 0

            def f(t: float, y: float) -> float:
                nonlocal calls
                del t, y
                calls += 1
                return 0.0

            with self.assertRaises(NumerionNumericalError, msg=f"Failed for {pair!r}"):
                euler(f, pair, 0.0, 1)
            self.assertEqual(calls, 0)

        if np.longdouble(0.0).dtype.itemsize > 8:
            ld_hi = np.longdouble(2**53) + np.longdouble(1)
            if ld_hi != np.longdouble(2**53):
                with self.assertRaises(NumerionNumericalError):
                    euler(lambda t, y: 0.0, (np.float64(2**53), ld_hi), 0.0, 1)

    def test_nu_d045_opaque_real_type_rejected_explicitly(self) -> None:
        calls = 0

        def f(t: float, y: float) -> float:
            nonlocal calls
            del t, y
            calls += 1
            return 0.0

        with self.assertRaises(NumerionNumericalError):
            euler(f, (_OpaqueReal(1.0), 1.0), 0.0, 1)
        self.assertEqual(calls, 0)

    def test_nu_d045_genuine_equal_mixed_type_endpoints_succeed(self) -> None:
        equal_pairs = [
            (2**53, float(2**53)),
            (np.float64(2**53), np.int64(2**53)),
            (np.float64(3.0), np.uint64(3)),
            (Fraction(3, 2), 1.5),
            (np.array(3.0), np.int64(3)),
            (np.longdouble(3.0), 3.0),
        ]
        for pair in equal_pairs:
            calls = 0

            def f(t: float, y: float) -> float:
                nonlocal calls
                del t, y
                calls += 1
                return 1.0 / 0.0

            res = rk4(f, pair, 1.0, 5)
            self.assertTrue(res.success)
            self.assertEqual(res.termination_reason, ODETerminationReason.ZERO_LENGTH_INTERVAL)
            self.assertEqual(calls, 0)
            self.assertEqual(res.function_evaluations, 0)

    def test_nu_d045_ordinary_valid_mixed_type_interval_succeeds(self) -> None:
        res = rk4(lambda t, y: 2.0 * t, (np.int64(0), np.float64(1.0)), 0.0, 4)
        self.assertTrue(res.success)
        self.assertAlmostEqual(float(res.y[-1]), 1.0, places=14)


if __name__ == "__main__":
    unittest.main()
