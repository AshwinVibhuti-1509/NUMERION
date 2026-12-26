"""Unit tests for numerion.roots (bisect, newton, secant) — M01-R1."""

from __future__ import annotations

import math
import unittest

from numerion import (
    BisectionResult,
    NumerionValidationError,
    RootResult,
    RootTraceEntry,
    TerminationReason,
    bisect,
    newton,
    secant,
)
from numerion.roots import _secant_balanced_step


class TestTerminationReasonValues(unittest.TestCase):
    def test_exact_lowercase_enum_values(self) -> None:
        expected = {
            "COMPUTED_ZERO": "computed_zero",
            "TOLERANCE_MET": "tolerance_met",
            "RESIDUAL_TOLERANCE_MET": "residual_tolerance_met",
            "MAX_ITERATIONS_REACHED": "max_iterations_reached",
            "ZERO_DERIVATIVE": "zero_derivative",
            "DENOMINATOR_ZERO": "denominator_zero",
            "DENOMINATOR_CANCELLATION": "denominator_cancellation",
            "NON_FINITE_EVALUATION": "non_finite_evaluation",
            "NON_FINITE_ARITHMETIC": "non_finite_arithmetic",
            "FLOATING_POINT_STAGNATION": "floating_point_stagnation",
        }
        self.assertEqual({m.name: m.value for m in TerminationReason}, expected)


class TestBisect(unittest.TestCase):
    def test_standard_convergence_sqrt2_and_complete_trace(self) -> None:
        res = bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12, record_trace=True)
        self.assertIsInstance(res, BisectionResult)
        self.assertTrue(res.converged)
        self.assertEqual(res.termination_reason, TerminationReason.TOLERANCE_MET)
        assert res.root is not None
        self.assertAlmostEqual(res.root, math.sqrt(2.0), places=11)
        self.assertEqual(res.residual, res.root * res.root - 2.0)
        self.assertEqual(res.derivative_evaluations, 0)
        self.assertEqual(res.function_evaluations, 2 + res.iterations)
        assert res.trace is not None
        # NU-D019: 2 initial finite endpoints + k completed midpoints
        self.assertEqual(len(res.trace), res.iterations + 2)
        self.assertEqual(len(res.trace), res.function_evaluations)
        self.assertEqual(res.trace[0], RootTraceEntry(0, 1.0, -1.0, None))
        self.assertEqual(res.trace[1], RootTraceEntry(0, 2.0, 2.0, None))
        self.assertEqual(res.trace[2].iteration, 1)
        self.assertEqual(res.trace[-1].x, res.root)
        self.assertEqual(res.trace[-1].fx, res.residual)

    def test_trace_enabled_vs_disabled_invariance(self) -> None:
        f = lambda x: math.cos(x) - x  # noqa: E731
        r_off = bisect(f, 0.0, 1.0, record_trace=False)
        r_on = bisect(f, 0.0, 1.0, record_trace=True)
        self.assertIsNone(r_off.trace)
        self.assertIsNotNone(r_on.trace)
        self.assertEqual(r_off.root, r_on.root)
        self.assertEqual(r_off.residual, r_on.residual)
        self.assertEqual(r_off.iterations, r_on.iterations)
        self.assertEqual(r_off.function_evaluations, r_on.function_evaluations)
        self.assertEqual(r_off.termination_reason, r_on.termination_reason)
        self.assertEqual(r_off.bracket, r_on.bracket)

    def test_reversed_endpoints_normalized_left_first(self) -> None:
        seen: list[float] = []

        def f(x: float) -> float:
            seen.append(x)
            return x - 1.0

        res = bisect(f, 3.0, 1.0, record_trace=True)
        self.assertEqual(seen, [1.0])
        self.assertTrue(res.converged)
        self.assertEqual(res.root, 1.0)
        self.assertEqual(res.bracket, (1.0, 1.0))
        self.assertEqual(res.bracket_half_width, 0.0)
        self.assertEqual(res.candidate_enclosure, 0.0)
        self.assertEqual(res.iterations, 0)
        self.assertEqual(res.function_evaluations, 1)
        self.assertEqual(res.termination_reason, TerminationReason.COMPUTED_ZERO)
        self.assertEqual(res.trace, (RootTraceEntry(0, 1.0, 0.0, 0.0),))

    def test_right_endpoint_zero_records_both_endpoints(self) -> None:
        res = bisect(lambda x: x - 2.0, 0.0, 2.0, record_trace=True)
        self.assertTrue(res.converged)
        self.assertEqual(res.root, 2.0)
        self.assertEqual(res.residual, 0.0)
        self.assertEqual(res.bracket, (2.0, 2.0))
        self.assertEqual(res.iterations, 0)
        self.assertEqual(res.function_evaluations, 2)
        self.assertEqual(res.termination_reason, TerminationReason.COMPUTED_ZERO)
        self.assertEqual(
            res.trace,
            (RootTraceEntry(0, 0.0, -2.0, None), RootTraceEntry(0, 2.0, 0.0, 0.0)),
        )

    def test_equal_endpoints_and_same_sign_raise(self) -> None:
        with self.assertRaises(NumerionValidationError):
            bisect(lambda x: x, 1.0, 1.0)
        with self.assertRaises(NumerionValidationError):
            bisect(lambda x: x * x + 1.0, -1.0, 1.0)

    def test_non_finite_endpoints_preserve_finite_trace_history(self) -> None:
        res_a = bisect(lambda x: math.nan, 0.0, 1.0, record_trace=True)
        self.assertFalse(res_a.converged)
        self.assertIsNone(res_a.root)
        self.assertEqual(res_a.trace, ())
        self.assertEqual(res_a.function_evaluations, 1)
        self.assertEqual(res_a.termination_reason, TerminationReason.NON_FINITE_EVALUATION)

        res_b = bisect(lambda x: -1.0 if x == 0.0 else math.inf, 0.0, 1.0, record_trace=True)
        self.assertFalse(res_b.converged)
        self.assertIsNone(res_b.root)
        self.assertEqual(res_b.function_evaluations, 2)
        self.assertEqual(res_b.trace, (RootTraceEntry(0, 0.0, -1.0, None),))
        self.assertEqual(res_b.termination_reason, TerminationReason.NON_FINITE_EVALUATION)

    def test_midpoint_non_finite_preserves_valid_candidate_and_trace(self) -> None:
        def f(x: float) -> float:
            if x == 0.0:
                return -1.0
            if x == 2.0:
                return 3.0
            return math.nan

        res = bisect(f, 0.0, 2.0, record_trace=True)
        self.assertFalse(res.converged)
        self.assertEqual(res.termination_reason, TerminationReason.NON_FINITE_EVALUATION)
        self.assertEqual(res.iterations, 0)
        self.assertEqual(res.function_evaluations, 3)
        self.assertEqual(res.root, 0.0)
        self.assertEqual(res.residual, -1.0)
        self.assertEqual(
            res.trace,
            (RootTraceEntry(0, 0.0, -1.0, None), RootTraceEntry(0, 2.0, 3.0, None)),
        )

    def test_max_iterations_and_ftol(self) -> None:
        res = bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-15, rtol=0.0, max_iter=3)
        self.assertFalse(res.converged)
        self.assertEqual(res.termination_reason, TerminationReason.MAX_ITERATIONS_REACHED)
        self.assertEqual(res.iterations, 3)
        self.assertEqual(res.function_evaluations, 5)

        res2 = bisect(lambda x: 1e-8 * (x - 1.23), 0.0, 3.0, atol=1e-15, rtol=0.0, ftol=1e-6)
        self.assertTrue(res2.converged)
        self.assertEqual(res2.termination_reason, TerminationReason.RESIDUAL_TOLERANCE_MET)


class TestNewton(unittest.TestCase):
    def test_quadratic_convergence_and_trace_invariance(self) -> None:
        f = lambda x: x * x - 2.0  # noqa: E731
        df = lambda x: 2.0 * x  # noqa: E731
        r_on = newton(f, df, 1.5, atol=1e-12, rtol=1e-12, record_trace=True)
        r_off = newton(f, df, 1.5, atol=1e-12, rtol=1e-12, record_trace=False)
        self.assertIsInstance(r_on, RootResult)
        self.assertTrue(r_on.converged)
        self.assertEqual(r_on.root, r_off.root)
        self.assertEqual(r_on.iterations, r_off.iterations)
        self.assertEqual(r_on.function_evaluations, r_off.function_evaluations)
        self.assertEqual(r_on.derivative_evaluations, r_off.derivative_evaluations)
        assert r_on.trace is not None
        self.assertEqual(r_on.trace[0], RootTraceEntry(0, 1.5, 0.25, None))
        self.assertEqual(len(r_on.trace), r_on.iterations + 1)

    def test_exact_callback_sequence_and_failure_modes(self) -> None:
        # Zero derivative
        res_zd = newton(lambda x: x * x + 1.0, lambda x: 2.0 * x, 0.0)
        self.assertEqual(res_zd.termination_reason, TerminationReason.ZERO_DERIVATIVE)
        self.assertEqual(res_zd.iterations, 0)

        # Non-finite derivative preserves latest valid candidate
        res_nf_df = newton(lambda x: x - 1.0, lambda x: math.nan, 2.0)
        self.assertEqual(res_nf_df.termination_reason, TerminationReason.NON_FINITE_EVALUATION)
        self.assertEqual(res_nf_df.root, 2.0)
        self.assertEqual(res_nf_df.residual, 1.0)
        self.assertEqual(res_nf_df.iterations, 0)

        # Non-finite proposed iterate (overflow in step)
        res_ovf = newton(lambda x: 1e308, lambda x: 1e-10, 1.0)
        self.assertEqual(res_ovf.termination_reason, TerminationReason.NON_FINITE_ARITHMETIC)
        self.assertEqual(res_ovf.root, 1.0)
        self.assertEqual(res_ovf.iterations, 0)

        # Non-finite new callback output preserves previous valid candidate
        res_nf_next = newton(
            lambda x: 1.0 if x == 2.0 else math.nan,
            lambda x: 1.0,
            2.0,
        )
        self.assertEqual(res_nf_next.termination_reason, TerminationReason.NON_FINITE_EVALUATION)
        self.assertEqual(res_nf_next.root, 2.0)
        self.assertEqual(res_nf_next.residual, 1.0)
        self.assertEqual(res_nf_next.iterations, 0)
        self.assertEqual(res_nf_next.function_evaluations, 2)

    def test_rootless_polynomial_and_two_cycle(self) -> None:
        # Rootless real polynomial f(x) = x^2 + 1
        res_rl = newton(lambda x: x * x + 1.0, lambda x: 2.0 * x, 1.0, max_iter=10)
        self.assertFalse(res_rl.converged)
        self.assertIn(
            res_rl.termination_reason,
            (TerminationReason.MAX_ITERATIONS_REACHED, TerminationReason.ZERO_DERIVATIVE),
        )

        # Classic Newton 2-cycle: f(x) = x^3 - 2x + 2 starting at x0 = 0.0 -> 0 -> 1 -> 0 -> 1
        res_cyc = newton(
            lambda x: x**3 - 2.0 * x + 2.0,
            lambda x: 3.0 * x**2 - 2.0,
            0.0,
            max_iter=10,
            record_trace=True,
        )
        self.assertFalse(res_cyc.converged)
        self.assertEqual(res_cyc.termination_reason, TerminationReason.MAX_ITERATIONS_REACHED)
        assert res_cyc.trace is not None
        xs = [e.x for e in res_cyc.trace[:5]]
        self.assertEqual(xs, [0.0, 1.0, 0.0, 1.0, 0.0])

    def test_initial_non_finite(self) -> None:
        res = newton(lambda x: math.nan, lambda x: 1.0, 1.0, record_trace=True)
        self.assertFalse(res.converged)
        self.assertIsNone(res.root)
        self.assertEqual(res.trace, ())
        self.assertEqual(res.termination_reason, TerminationReason.NON_FINITE_EVALUATION)


class TestSecant(unittest.TestCase):
    def test_superlinear_convergence_and_negative_scaling_invariance(self) -> None:
        r_pos = secant(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12, record_trace=True)
        r_neg = secant(
            lambda x: -(x * x - 2.0), 1.0, 2.0, atol=1e-12, rtol=1e-12, record_trace=False
        )
        self.assertTrue(r_pos.converged and r_neg.converged)
        assert r_pos.root is not None and r_neg.root is not None
        self.assertAlmostEqual(r_pos.root, r_neg.root, places=13)
        self.assertEqual(r_pos.iterations, r_neg.iterations)
        assert r_pos.trace is not None
        self.assertEqual(len(r_pos.trace), r_pos.iterations + 2)
        self.assertIsNone(r_pos.trace[0].step_or_enclosure)
        self.assertIsNone(r_pos.trace[1].step_or_enclosure)

    def test_direct_balanced_step_helper(self) -> None:
        # Exact step = (1e300 * 1e-300) / 5e299 = 2e-300 without intermediate underflow.
        step = _secant_balanced_step(1e300, 1e-300, 5e299)
        self.assertAlmostEqual(step, 2e-300, delta=1e-314)
        # Genuine overflow returns signed inf.
        ovf = _secant_balanced_step(-1e300, 1e300, 1e-100)
        self.assertTrue(math.isinf(ovf) and ovf < 0.0)

    def test_equal_seeds_denominator_zero_and_cancellation(self) -> None:
        with self.assertRaises(NumerionValidationError):
            secant(lambda x: x - 1.0, 1.5, 1.5)

        res_dz = secant(lambda x: x * x - 2.0, -1.0, 1.0)
        self.assertEqual(res_dz.termination_reason, TerminationReason.DENOMINATOR_ZERO)
        self.assertEqual(res_dz.iterations, 0)

        res_dc = secant(lambda x: 1.0 + 1e-15 * x, 0.0, 1.0)
        self.assertEqual(res_dc.termination_reason, TerminationReason.DENOMINATOR_CANCELLATION)
        self.assertEqual(res_dc.iterations, 0)


if __name__ == "__main__":
    unittest.main()
