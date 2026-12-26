"""Unit tests for numerion.analysis — M01-R1."""

from __future__ import annotations

import math
import sys
import unittest

from numerion import (
    NumerionNumericalError,
    NumerionValidationError,
    absolute_error,
    estimate_convergence_order,
    relative_error,
)
from numerion.analysis import _log_ratio

try:
    import mpmath

    HAS_MPMATH = True
except ImportError:  # pragma: no cover
    HAS_MPMATH = False


class TestErrorUtilities(unittest.TestCase):
    def test_absolute_error(self) -> None:
        self.assertEqual(absolute_error(1.5, 1.0), 0.5)
        self.assertEqual(absolute_error(1.0, 1.5), 0.5)
        self.assertEqual(absolute_error(0.0, 0.0), 0.0)
        with self.assertRaises(NumerionNumericalError):
            absolute_error(1e308, -1e308)

    def test_relative_error(self) -> None:
        self.assertEqual(relative_error(0.0, 0.0), 0.0)
        self.assertAlmostEqual(relative_error(1.1, 1.0), 0.1, places=15)
        with self.assertRaises(ZeroDivisionError):
            relative_error(1e-12, 0.0)
        with self.assertRaises(NumerionNumericalError):
            relative_error(1e308, 1e-308)


class TestEstimateConvergenceOrder(unittest.TestCase):
    def test_log_ratio_antisymmetry_and_boundaries(self) -> None:
        u = math.ulp(0.0)
        min_norm = sys.float_info.min
        below_min_norm = math.nextafter(min_norm, 0.0)

        pairs = [
            (2.0, 1.0),
            (1.0, math.nextafter(1.0, math.inf)),
            (1e100, math.nextafter(1e100, 0.0)),
            (2.0 * u, u),
            (min_norm, below_min_norm),  # Normal/subnormal boundary
            (1e300, 1e-300),
        ]
        for a, b in pairs:
            self.assertEqual(_log_ratio(a, b), -_log_ratio(b, a))
            self.assertEqual(_log_ratio(a, a), 0.0)

        if HAS_MPMATH:
            mpmath.mp.dps = 60
            for a, b in pairs:
                ref = float(mpmath.log(mpmath.mpf(a) / mpmath.mpf(b)))
                got = _log_ratio(a, b)
                self.assertLessEqual(abs(got - ref), 1e-13 * max(1.0, abs(ref)))

    def test_second_and_fourth_order(self) -> None:
        hs = [0.5, 0.25, 0.125, 0.0625]
        p2 = estimate_convergence_order(hs, [h**2 for h in hs])
        p4 = estimate_convergence_order(hs, [h**4 for h in hs])
        for val in p2:
            assert val is not None
            self.assertAlmostEqual(val, 2.0, places=12)
        for val in p4:
            assert val is not None
            self.assertAlmostEqual(val, 4.0, places=12)

    def test_zero_and_negative_orders_preserved(self) -> None:
        orders = estimate_convergence_order([0.5, 0.25, 0.125], [1.0, 1.0, 2.0])
        self.assertEqual(orders[0], 0.0)
        assert orders[1] is not None
        self.assertAlmostEqual(orders[1], -1.0, places=12)

    def test_zero_error_yields_none(self) -> None:
        orders = estimate_convergence_order([0.5, 0.25, 0.125], [0.1, 0.0, 0.01])
        self.assertEqual(orders, (None, None))

    def test_validation_rejects_invalid_inputs(self) -> None:
        for hs, es in (
            ([0.5], [0.1]),
            ([0.5, 0.25], [0.1]),
            ([0.5, 0.5], [0.1, 0.05]),
            ([0.25, 0.5], [0.1, 0.05]),
            ([0.5, 0.0], [0.1, 0.05]),
            ([0.5, 0.25], [0.1, -0.05]),
            ([0.5, math.nan], [0.1, 0.05]),
        ):
            with self.assertRaises(NumerionValidationError):
                estimate_convergence_order(hs, es)


if __name__ == "__main__":
    unittest.main()
