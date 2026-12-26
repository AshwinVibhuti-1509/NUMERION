"""Unit tests for numerion.integration (trapezoidal and simpson) — M01-R1."""

from __future__ import annotations

import math
import unittest

from numerion import (
    NonFiniteEvaluationError,
    NumerionNumericalError,
    NumerionValidationError,
    QuadratureResult,
    absolute_error,
    estimate_convergence_order,
    simpson,
    trapezoidal,
)


class TestQuadrature(unittest.TestCase):
    def test_trapezoidal_exact_for_affine(self) -> None:
        res = trapezoidal(lambda x: 3.0 * x + 2.0, 1.0, 5.0, 4)
        self.assertIsInstance(res, QuadratureResult)
        self.assertAlmostEqual(res.value, 44.0, places=14)
        self.assertEqual(res.subintervals, 4)
        self.assertEqual(res.step_size, 1.0)
        self.assertEqual(res.function_evaluations, 5)
        self.assertEqual(res.bounds, (1.0, 5.0))

    def test_simpson_exact_for_cubic(self) -> None:
        res = simpson(lambda x: x**3 - 2.0 * x**2 + 3.0 * x + 1.0, 0.0, 2.0, 2)
        self.assertAlmostEqual(res.value, 20.0 / 3.0, places=14)
        self.assertEqual(res.function_evaluations, 3)

    def test_reversed_bounds_and_signed_error_semantics(self) -> None:
        # For f(x) = x^2 on [0, 1], f''(x) = 2 > 0, so E_T = exact - estimate < 0.
        exact = 1.0 / 3.0
        rt = trapezoidal(lambda x: x * x, 0.0, 1.0, 4)
        signed_err = exact - rt.value
        self.assertLess(signed_err, 0.0)

        fwd_t = trapezoidal(math.sin, 0.0, math.pi, 100)
        rev_t = trapezoidal(math.sin, math.pi, 0.0, 100)
        self.assertAlmostEqual(fwd_t.value, -rev_t.value, places=14)
        self.assertLess(rev_t.step_size, 0.0)

        fwd_s = simpson(math.sin, 0.0, math.pi, 100)
        rev_s = simpson(math.sin, math.pi, 0.0, 100)
        self.assertAlmostEqual(fwd_s.value, -rev_s.value, places=14)
        self.assertLess(rev_s.step_size, 0.0)

    def test_aligned_partition_additivity_vs_incompatible_partition(self) -> None:
        f = math.exp
        # Aligned split at midpoint 0.5 with n=4 + n=4 equals n=8 on [0, 1]
        whole = simpson(f, 0.0, 1.0, 8).value
        part1 = simpson(f, 0.0, 0.5, 4).value
        part2 = simpson(f, 0.5, 1.0, 4).value
        self.assertAlmostEqual(whole, part1 + part2, places=14)

        # Incompatible split at 0.3 with n=2 + n=2 does NOT share the n=4 panel nodes of [0, 1]
        incompat = simpson(f, 0.0, 0.3, 2).value + simpson(f, 0.3, 1.0, 2).value
        whole4 = simpson(f, 0.0, 1.0, 4).value
        self.assertNotAlmostEqual(whole4, incompat, places=6)

    def test_non_smooth_integrand_order_deterioration(self) -> None:
        # integral_0^1 sqrt(x) dx = 2/3; derivative singular at x=0 -> order ~1.5, not 4.0
        exact = 2.0 / 3.0
        ns = [16, 32, 64, 128]
        hs = [1.0 / n for n in ns]
        errs = [absolute_error(simpson(math.sqrt, 0.0, 1.0, n).value, exact) for n in ns]
        orders = estimate_convergence_order(hs, errs)
        assert orders[-1] is not None
        self.assertLess(orders[-1], 2.0)

    def test_equal_bounds_zero_evaluations_after_validation(self) -> None:
        calls = 0

        def f(x: float) -> float:
            nonlocal calls
            calls += 1
            return x

        res_t = trapezoidal(f, 2.5, 2.5, 10)
        self.assertEqual(res_t.value, 0.0)
        self.assertEqual(res_t.function_evaluations, 0)
        self.assertEqual(calls, 0)

        with self.assertRaises(NumerionValidationError):
            simpson(f, 2.5, 2.5, 3)
        with self.assertRaises(NumerionValidationError):
            trapezoidal(f, 2.5, 2.5, 0)
        with self.assertRaises(NumerionValidationError):
            trapezoidal(f, 2.5, 2.5, 11, max_subintervals=10)

    def test_callback_order_and_endpoint_pinning(self) -> None:
        visited: list[float] = []

        def f(x: float) -> float:
            visited.append(x)
            return x

        a, b, n = 0.1, 0.9, 8
        trapezoidal(f, a, b, n)
        self.assertEqual(len(visited), n + 1)
        self.assertEqual(visited[0], a)
        self.assertEqual(visited[-1], b)
        self.assertTrue(all(visited[i] < visited[i + 1] for i in range(n)))

    def test_non_finite_callback_stops_immediately(self) -> None:
        calls = 0

        def f(x: float) -> float:
            nonlocal calls
            calls += 1
            return math.nan if x > 0.4 else x

        with self.assertRaises(NonFiniteEvaluationError) as ctx:
            trapezoidal(f, 0.0, 1.0, 4)
        self.assertIn("index 2", str(ctx.exception))
        self.assertEqual(calls, 3)  # i=0, 1, 2 only; no further evaluations

    def test_grid_collapse_and_overflowing_span_fallback(self) -> None:
        with self.assertRaises(NumerionNumericalError):
            trapezoidal(lambda x: 1.0, 1e16, 1e16 + 2.0, 4)

        res = trapezoidal(lambda x: 1e-308, -1e308, 1e308, 4)
        self.assertAlmostEqual(res.value, 2.0, places=12)
        self.assertEqual(res.function_evaluations, 5)


if __name__ == "__main__":
    unittest.main()
