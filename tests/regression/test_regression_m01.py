"""Mandatory M01, M01-R1, and M01-R2 regression tests covering NU-D002..NU-D023."""

from __future__ import annotations

import math
import sys
import tracemalloc
import unittest
from fractions import Fraction

from numerion import (
    NonFiniteEvaluationError,
    NumerionNumericalError,
    NumerionValidationError,
    RootTraceEntry,
    TerminationReason,
    bisect,
    estimate_convergence_order,
    newton,
    secant,
    simpson,
    trapezoidal,
)
from numerion.integration import _GRID_DISTORTION_RTOL, _exceeds_relative_distortion


class TestRegressionM01(unittest.TestCase):
    # --- M00-R2 inherited regression contracts ---

    def test_nu_d012_adjacent_normal_floats_enclosure_not_half_width(self) -> None:
        a = 1.0
        b = math.nextafter(a, math.inf)
        width = b - a
        half = 0.5 * width
        res = bisect(
            lambda x: -1.0 if x <= a else 2.0,
            a,
            b,
            atol=0.75 * width,
            rtol=0.0,
            record_trace=True,
        )
        self.assertFalse(res.converged)
        self.assertEqual(res.termination_reason, TerminationReason.FLOATING_POINT_STAGNATION)
        self.assertEqual(res.root, a)
        self.assertEqual(res.bracket_half_width, half)
        self.assertEqual(res.candidate_enclosure, width)
        self.assertEqual(res.iterations, 0)
        self.assertEqual(res.function_evaluations, 2)
        # NU-D019: trace preserves both evaluated endpoints even on immediate stagnation
        self.assertEqual(
            res.trace,
            (RootTraceEntry(0, a, -1.0, None), RootTraceEntry(0, b, 2.0, None)),
        )

        res_ok = bisect(lambda x: -1.0 if x <= a else 2.0, a, b, atol=width, rtol=0.0)
        self.assertTrue(res_ok.converged)
        self.assertEqual(res_ok.termination_reason, TerminationReason.TOLERANCE_MET)

    def test_nu_d012_subnormal_adjacent_floats_no_false_convergence(self) -> None:
        a = 0.0
        b = math.nextafter(0.0, math.inf)
        res = bisect(lambda x: -1.0 if x == 0.0 else 2.0, a, b, atol=0.0, rtol=1e-12)
        self.assertFalse(res.converged)
        self.assertEqual(res.termination_reason, TerminationReason.FLOATING_POINT_STAGNATION)
        self.assertEqual(res.bracket_half_width, 0.0)
        self.assertEqual(res.candidate_enclosure, b)

    def test_nu_d013_newton_unchanged_iterate_stagnation_not_tolerance_met(self) -> None:
        calls = 0

        def f(x: float) -> float:
            nonlocal calls
            calls += 1
            return 2.0 + math.sin(1e300 * (x - 1.0))

        def df(x: float) -> float:
            return 1e300 * math.cos(1e300 * (x - 1.0))

        res = newton(f, df, 1.0, atol=1.0, rtol=1e-12)
        self.assertFalse(res.converged)
        self.assertEqual(res.termination_reason, TerminationReason.FLOATING_POINT_STAGNATION)
        self.assertEqual(res.iterations, 0)
        self.assertEqual(calls, 1)

    def test_nu_d013_secant_x0_finite_x1_nonfinite_preserves_x0(self) -> None:
        res = secant(lambda x: 3.0 if x == 1.0 else math.nan, 1.0, 2.0)
        self.assertFalse(res.converged)
        self.assertEqual(res.termination_reason, TerminationReason.NON_FINITE_EVALUATION)
        self.assertEqual(res.root, 1.0)
        self.assertEqual(res.residual, 3.0)
        self.assertEqual(res.iterations, 0)
        self.assertEqual(res.function_evaluations, 2)

    def test_nu_d014_secant_exponent_balanced_step_avoids_intermediate_underflow(self) -> None:
        x0, x1 = 0.0, 1e-300

        def f(x: float) -> float:
            if x == x0:
                return 5e299
            if x == x1:
                return 1e300
            return 0.0

        res = secant(f, x0, x1, atol=1e-12, rtol=1e-12)
        self.assertTrue(res.converged)
        self.assertEqual(res.termination_reason, TerminationReason.COMPUTED_ZERO)
        self.assertEqual(res.iterations, 1)
        assert res.root is not None
        self.assertAlmostEqual(res.root, -1e-300, delta=1e-314)

    def test_nu_d014_computed_zero_precedence_all_solvers(self) -> None:
        # Newly evaluated candidate (iteration 1) hits exact 0.0 while eff_tol overflows!
        rb = bisect(lambda x: x - 5e307, 0.0, 1e308, atol=1.0, rtol=1e10)
        self.assertTrue(rb.converged)
        self.assertEqual(rb.iterations, 1)
        self.assertEqual(rb.termination_reason, TerminationReason.COMPUTED_ZERO)

        rn = newton(lambda x: x - 5e307, lambda x: 1.0, 6e307, atol=1.0, rtol=1e10)
        self.assertTrue(rn.converged)
        self.assertEqual(rn.iterations, 1)
        self.assertEqual(rn.termination_reason, TerminationReason.COMPUTED_ZERO)

        rs = secant(lambda x: x - 5e307, 6e307, 7e307, atol=1.0, rtol=1e10)
        self.assertTrue(rs.converged)
        self.assertEqual(rs.iterations, 1)
        self.assertEqual(rs.termination_reason, TerminationReason.COMPUTED_ZERO)

        # Nonzero residual with overflowing eff_tol -> NON_FINITE_ARITHMETIC in all 3 solvers
        rb_o = bisect(lambda x: x - 4e307, 1e307, 1e308, atol=1.0, rtol=1e10)
        self.assertEqual(rb_o.termination_reason, TerminationReason.NON_FINITE_ARITHMETIC)
        rn_o = newton(
            lambda x: 1.0 if x != 5e307 else 0.5,
            lambda x: 1e-300,
            6e307,
            atol=1.0,
            rtol=1e10,
        )
        self.assertEqual(rn_o.termination_reason, TerminationReason.NON_FINITE_ARITHMETIC)
        rs_o = secant(
            lambda x: 1.0 if x == 6e307 else (2.0 if x == 7e307 else 0.5),
            6e307,
            7e307,
            atol=1.0,
            rtol=1e10,
        )
        self.assertEqual(rs_o.termination_reason, TerminationReason.NON_FINITE_ARITHMETIC)

    def test_nu_d007_simpson_odd_n_with_equal_bounds_raises(self) -> None:
        with self.assertRaises(NumerionValidationError):
            simpson(lambda x: x, 1.0, 1.0, 3)

    def test_nu_d015_sterbenz_convergence_order_edge_cases(self) -> None:
        h1 = 1e100
        h2 = math.nextafter(h1, 0.0)
        e1 = 1e50
        e2 = math.nextafter(math.nextafter(e1, 0.0), 0.0)
        orders = estimate_convergence_order([h1, h2], [e1, e2])
        assert orders[0] is not None
        self.assertTrue(math.isfinite(orders[0]) and orders[0] > 0.0)

        orders_wide = estimate_convergence_order([1e300, 1e-300], [1e100, 1e-100])
        assert orders_wide[0] is not None
        self.assertAlmostEqual(orders_wide[0], 1.0 / 3.0, places=12)

        u = math.ulp(0.0)
        orders_sub = estimate_convergence_order([2.0 * u, u], [4.0 * u, u])
        assert orders_sub[0] is not None
        self.assertAlmostEqual(orders_sub[0], 2.0, places=12)

    # --- NU-D016: Quadrature intermediate underflow ---

    def test_nu_d016_four_supervisor_counterexamples_and_reversals(self) -> None:
        u = math.ulp(0.0)
        # Case A
        self.assertEqual(trapezoidal(lambda x: u, 0.0, 1.0, 1).value, u)
        self.assertEqual(trapezoidal(lambda x: u, 1.0, 0.0, 1).value, -u)
        # Case B
        self.assertEqual(trapezoidal(lambda x: u, 0.0, 2.0, 1).value, 2.0 * u)
        self.assertEqual(trapezoidal(lambda x: u, 2.0, 0.0, 1).value, -2.0 * u)
        # Case C
        self.assertEqual(simpson(lambda x: 1.0, 0.0, 2.0 * u, 2).value, 2.0 * u)
        self.assertEqual(simpson(lambda x: 1.0, 2.0 * u, 0.0, 2).value, -2.0 * u)
        # Case D (verified against exact Fraction reference)
        expected_d = float(Fraction(2) * Fraction(u) * Fraction(1e300))
        res_d = simpson(lambda x: 1e300, 0.0, 2.0 * u, 2)
        res_d_rev = simpson(lambda x: 1e300, 2.0 * u, 0.0, 2)
        self.assertLessEqual(abs(res_d.value - expected_d), 1e-37)
        self.assertEqual(res_d_rev.value, -res_d.value)

    def test_nu_d016_near_subnormal_overflow_underflow_and_cancellation(self) -> None:
        u = math.ulp(0.0)
        min_norm = sys.float_info.min
        # Normal/subnormal boundary integrand
        res_b = trapezoidal(lambda x: min_norm, 0.0, 1.0, 4)
        self.assertAlmostEqual(res_b.value, min_norm, delta=1e-320)

        # Finite representable final result despite extreme intermediate scale
        res_ext = trapezoidal(lambda x: 1e300, 0.0, 1e-300, 2)
        self.assertAlmostEqual(res_ext.value, 1.0, places=12)

        # Genuine final-result overflow raises NumerionNumericalError
        with self.assertRaises(NumerionNumericalError):
            trapezoidal(lambda x: 1e200, 0.0, 1e200, 1)

        # Legitimate final-result underflow: exact integral = 0.25 * u < 0.5 * u -> 0.0
        self.assertEqual(trapezoidal(lambda x: u, 0.0, 0.25, 1).value, 0.0)

        # Cancellation-dominated weighted sum (exact integral = 0.0)
        res_cancel = simpson(
            lambda x: 1e16 if x < 0.5 else (-1e16 if x > 0.5 else 0.0),
            0.0,
            1.0,
            4,
        )
        self.assertEqual(res_cancel.value, 0.0)

    # --- NU-D017 & NU-D023: Materially distorted uniform grids & subnormal guard ---

    def test_nu_d017_reject_distorted_grids_both_orientations(self) -> None:
        u = math.ulp(0.0)
        for rule in (trapezoidal, simpson):
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: x - 1e16, 1e16, 1e16 + 6.0, 2)
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: x - 1e16, 1e16 + 6.0, 1e16, 2)
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: 1.0, 0.0, 3.0 * u, 2)
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: 1.0, 3.0 * u, 0.0, 2)

        # Adequately resolved ordinary grids MUST NOT be rejected
        self.assertAlmostEqual(trapezoidal(math.sin, 0.0, math.pi, 1000).value, 2.0, places=5)
        self.assertAlmostEqual(simpson(math.sin, 0.0, math.pi, 1000).value, 2.0, places=11)
        self.assertAlmostEqual(
            trapezoidal(lambda x: 1.0, 1000.0, 1001.0, 10_000).value,
            1.0,
            places=11,
        )

    def test_nu_d023_subnormal_1001u_counterexample_rejected_both_orientations(self) -> None:
        """Supervisor NU-D023 counterexample: [0, 1001*u], n=2 has 0.2% distortion."""
        u = math.ulp(0.0)
        b = 1001 * u
        # Confirm exact rational distortion is 1/500 = 0.002 > 0.001
        h = (b - 0.0) / 2
        dx2 = b - h
        exact_rel = abs(Fraction(dx2) - Fraction(h)) / abs(Fraction(h))
        self.assertEqual(exact_rel, Fraction(1, 500))
        self.assertGreater(exact_rel, Fraction(_GRID_DISTORTION_RTOL))

        for rule in (trapezoidal, simpson):
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: 1e300, 0.0, b, 2)
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: 1e300, b, 0.0, 2)

    def test_nu_d023_threshold_boundary_below_at_and_above_rtol(self) -> None:
        """Verify subnormal grids immediately below, at, and above 0.1% threshold."""
        u = math.ulp(0.0)
        # Immediately above threshold: b = 1997*u, n = 2 -> h = 998*u, dx2 = 999*u, rel = 1/998
        b_above = 1997 * u
        h_above = b_above / 2
        self.assertGreater(
            abs(Fraction(b_above - h_above) - Fraction(h_above)) / Fraction(h_above),
            Fraction(1, 1000),
        )
        for rule in (trapezoidal, simpson):
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: 1.0, 0.0, b_above, 2)
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: 1.0, b_above, 0.0, 2)

        # At threshold: b = 2001*u, n = 2 -> h = 1000*u, dx2 = 1001*u, rel = 1/1000 == 0.001
        b_at = 2001 * u
        for rule in (trapezoidal, simpson):
            res = rule(lambda x: 1.0, 0.0, b_at, 2)
            self.assertTrue(math.isfinite(res.value))
            res_rev = rule(lambda x: 1.0, b_at, 0.0, 2)
            self.assertEqual(res_rev.value, -res.value)

        # Immediately below threshold: b = 2003*u, n = 2 -> h = 1002*u, dx2 = 1001*u, rel = 1/1002
        b_below = 2003 * u
        h_below = b_below / 2
        self.assertLess(
            abs(Fraction(b_below - h_below) - Fraction(h_below)) / Fraction(h_below),
            Fraction(1, 1000),
        )
        for rule in (trapezoidal, simpson):
            res = rule(lambda x: 1.0, 0.0, b_below, 2)
            self.assertTrue(math.isfinite(res.value))

    def test_nu_d023_normal_subnormal_boundary_and_helper_guards(self) -> None:
        """Verify normal/subnormal boundary grids and overflow/sign guards in helper."""
        min_norm = sys.float_info.min
        # Exact normal/subnormal boundary grid: [0, 2 * min_norm], n = 2 -> exact h = min_norm
        for rule in (trapezoidal, simpson):
            res = rule(lambda x: 1.0, 0.0, 2.0 * min_norm, 2)
            self.assertAlmostEqual(res.value, 2.0 * min_norm, delta=1e-320)
            res_rev = rule(lambda x: 1.0, 2.0 * min_norm, 0.0, 2)
            self.assertEqual(res_rev.value, -res.value)

        # Helper direct guard checks: opposite signs, zero, non-finite, overflowing ratio
        self.assertTrue(_exceeds_relative_distortion(-1.0, 1.0))
        self.assertTrue(_exceeds_relative_distortion(0.0, 1.0))
        self.assertTrue(_exceeds_relative_distortion(1.0, 0.0))
        self.assertTrue(_exceeds_relative_distortion(math.inf, 1.0))
        self.assertTrue(_exceeds_relative_distortion(1e308, 1e-300))
        self.assertFalse(_exceeds_relative_distortion(1.0, 1.0))
        self.assertFalse(_exceeds_relative_distortion(-500 * math.ulp(0.0), -500 * math.ulp(0.0)))
        self.assertTrue(_exceeds_relative_distortion(-501 * math.ulp(0.0), -500 * math.ulp(0.0)))

    # --- NU-D018: Preserve user callback exceptions ---

    def test_nu_d018_callback_exception_identity_and_no_further_evals(self) -> None:
        class CustomUserError(Exception):
            pass

        for exc_obj in (
            OverflowError("from callback"),
            ValueError("bad value from callback"),
            CustomUserError("custom callback error"),
            NumerionNumericalError("user-raised numerical error"),
        ):
            for rule in (trapezoidal, simpson):
                calls = 0

                def f(x: float, _exc: BaseException = exc_obj) -> float:
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise _exc
                    return 1.0

                with self.assertRaises(type(exc_obj)) as ctx:
                    rule(f, 0.0, 1.0, 4)
                self.assertIs(ctx.exception, exc_obj)
                self.assertEqual(calls, 2)  # Stopped immediately on failure

        # Internal fsum overflow (NOT from callback) MUST still raise NumerionNumericalError
        for rule in (trapezoidal, simpson):
            with self.assertRaises(NumerionNumericalError):
                rule(lambda x: 1e308, 0.0, 1.0, 4)

        # Non-finite callback return MUST still raise NonFiniteEvaluationError
        for rule in (trapezoidal, simpson):
            with self.assertRaises(NonFiniteEvaluationError):
                rule(lambda x: math.inf, 0.0, 1.0, 2)

    # --- Streaming bounded memory ---

    def test_quadrature_streaming_bounded_memory(self) -> None:
        for rule in (trapezoidal, simpson):
            tracemalloc.start()
            try:
                tracemalloc.reset_peak()
                res = rule(lambda x: x * x, 0.0, 1.0, 100_000)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertAlmostEqual(res.value, 1.0 / 3.0, places=10)
            self.assertLess(peak, 256 * 1024)


if __name__ == "__main__":
    unittest.main()
