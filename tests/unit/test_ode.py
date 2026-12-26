"""Unit, stage-order, callback-isolation, validation, and failure tests for numerion.ode."""

from __future__ import annotations

import math
import unittest

import numpy as np

from numerion import (
    NumerionNumericalError,
    NumerionValidationError,
    ODEResult,
    ODETerminationReason,
    euler,
    rk2,
    rk4,
)


class TestODEOrdinaryScalarAndVector(unittest.TestCase):
    """Section 27: Mandatory ordinary scalar and vector ODE verification."""

    def test_constant_and_zero_derivatives_scalar(self) -> None:
        for fn, mult in [(euler, 1), (rk2, 2), (rk4, 4)]:
            r_zero = fn(lambda t, y: 0.0, (0.0, 2.0), 3.5, 10)
            self.assertTrue(r_zero.success)
            self.assertEqual(r_zero.termination_reason, ODETerminationReason.COMPLETED)
            self.assertEqual(r_zero.steps_taken, 10)
            self.assertEqual(r_zero.function_evaluations, 10 * mult)
            self.assertEqual(r_zero.t.shape, (11,))
            self.assertEqual(r_zero.y.shape, (11,))
            np.testing.assert_array_equal(r_zero.y, np.full(11, 3.5))

            r_const = fn(lambda t, y: 2.5, (1.0, 3.0), -1.0, 8)
            self.assertEqual(r_const.t[0], 1.0)
            self.assertEqual(r_const.t[-1], 3.0)
            self.assertAlmostEqual(float(r_const.y[-1]), -1.0 + 2.5 * 2.0, places=13)

    def test_exponential_time_dependent_and_nonlinear_ivps(self) -> None:
        # y' = y, y(0) = 1 -> e
        r_e = euler(lambda t, y: y, (0.0, 1.0), 1.0, 200)
        r_2 = rk2(lambda t, y: y, (0.0, 1.0), 1.0, 100)
        r_4 = rk4(lambda t, y: y, (0.0, 1.0), 1.0, 50)
        self.assertLess(abs(float(r_e.y[-1]) - math.e), 1e-2)
        self.assertLess(abs(float(r_2.y[-1]) - math.e), 1e-4)
        self.assertLess(abs(float(r_4.y[-1]) - math.e), 1e-8)

        # y' = -y, y(0) = 1 -> exp(-1)
        r_decay = rk4(lambda t, y: -y, (0.0, 1.0), 1.0, 50)
        self.assertAlmostEqual(float(r_decay.y[-1]), math.exp(-1.0), places=9)

        # Time-dependent y' = t -> y(t) = y0 + t^2/2 (RK2 and RK4 exact up to roundoff)
        for fn in (rk2, rk4):
            r_t = fn(lambda t, y: t, (0.0, 2.0), 1.0, 4)
            self.assertAlmostEqual(float(r_t.y[-1]), 3.0, places=14)

        # Time-dependent cubic y' = 3*t^2 -> y(t) = t^3 (RK4 exact up to roundoff)
        r_poly = rk4(lambda t, y: 3.0 * t * t, (0.0, 2.0), 0.0, 4)
        self.assertAlmostEqual(float(r_poly.y[-1]), 8.0, places=13)

        # Smooth nonlinear logistic ODE: y' = y*(1 - y), y(0) = 0.5 -> 1 / (1 + exp(-t))
        r_log = rk4(lambda t, y: y * (1.0 - y), (0.0, 2.0), 0.5, 80)
        exact = 1.0 / (1.0 + math.exp(-2.0))
        self.assertAlmostEqual(float(r_log.y[-1]), exact, places=9)

    def test_hand_calculated_one_step_and_backward_time(self) -> None:
        # y' = t + y, y(0) = 1, h = 0.5
        f = lambda t, y: t + y  # noqa: E731
        # Euler: y1 = 1 + 0.5 * 1 = 1.5
        self.assertAlmostEqual(float(euler(f, (0.0, 0.5), 1.0, 1).y[-1]), 1.5, places=15)
        # Midpoint RK2: k1=1, y_mid=1.25, t_mid=0.25, k2=1.5, y1=1 + 0.5*1.5 = 1.75
        self.assertAlmostEqual(float(rk2(f, (0.0, 0.5), 1.0, 1).y[-1]), 1.75, places=15)
        # RK4: k1=1, k2=0.25+1.25=1.5, k3=0.25+1.375=1.625, k4=0.5+1.8125=2.3125
        # y1 = 1 + (0.5/6)*(1 + 3 + 3.25 + 2.3125) = 1 + 9.5625/12 = 1.796875
        self.assertAlmostEqual(float(rk4(f, (0.0, 0.5), 1.0, 1).y[-1]), 1.796875, places=15)

        # Backward time integration: y' = y from t=1 to t=0 starting at e -> ~1.0
        r_back = rk4(lambda t, y: y, (1.0, 0.0), math.e, 40)
        self.assertEqual(r_back.t[0], 1.0)
        self.assertEqual(r_back.t[-1], 0.0)
        self.assertLess(r_back.step_size, 0.0)
        self.assertAlmostEqual(float(r_back.y[-1]), 1.0, places=8)

    def test_vector_contracts_and_caller_non_mutation(self) -> None:
        # Length-1 vector must remain a vector with shape (m, 1)
        for fn in (euler, rk2, rk4):
            r1 = fn(lambda t, y: -y, (0.0, 1.0), [1.0], 10)
            self.assertEqual(r1.y.shape, (11, 1))
            self.assertFalse(r1.t.flags.writeable)
            self.assertFalse(r1.y.flags.writeable)

        # 0-D NumPy array accepted as scalar
        r0d = rk4(lambda t, y: y, (0.0, 1.0), np.array(1.0), 10)
        self.assertEqual(r0d.y.shape, (11,))

        # Coupled harmonic oscillator u' = v, v' = -u
        def osc(t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], -y[0]], dtype=np.float64)

        r_osc = rk4(osc, (0.0, math.pi), np.array([1.0, 0.0]), 100)
        self.assertEqual(r_osc.y.shape, (101, 2))
        np.testing.assert_allclose(r_osc.y[-1], [-1.0, 0.0], atol=1e-7)

        # Non-contiguous and read-only input vectors + caller non-mutation
        raw = np.array([1.0, 99.0, 2.0, 88.0], dtype=np.float64)
        y0_view = raw[::2]
        self.assertFalse(y0_view.flags.c_contiguous)
        y0_ro = np.array([1.0, 2.0], dtype=np.float64)
        y0_ro.flags.writeable = False

        r_nc = rk2(lambda t, y: np.array([-y[0], -2.0 * y[1]]), (0.0, 0.5), y0_view, 20)
        r_ro = rk2(lambda t, y: np.array([-y[0], -2.0 * y[1]]), (0.0, 0.5), y0_ro, 20)
        np.testing.assert_array_equal(r_nc.y, r_ro.y)
        np.testing.assert_array_equal(raw, [1.0, 99.0, 2.0, 88.0])


class TestODEStagesAndCallbackContracts(unittest.TestCase):
    """Sections 19, 20, 28: Exact stage ordering, isolation, buffer reuse, exceptions."""

    def test_exact_stage_times_and_states_and_rk2_not_heun(self) -> None:
        # Non-autonomous state-dependent f(t, y) = 2*t + 3*y
        def make_recorder():
            calls: list[tuple[float, float]] = []

            def f(t: float, y: float) -> float:
                calls.append((t, y))
                return 2.0 * t + 3.0 * y

            return f, calls

        # Euler: 1 call at (0.0, 1.0)
        f_e, calls_e = make_recorder()
        euler(f_e, (0.0, 0.5), 1.0, 1)
        self.assertEqual(calls_e, [(0.0, 1.0)])

        # Midpoint RK2: k1=3 at (0.0, 1.0), y_mid = 1 + 0.25*3 = 1.75 at t_mid=0.25
        # Heun's method would evaluate at (0.5, 2.5) instead!
        f_2, calls_2 = make_recorder()
        rk2(f_2, (0.0, 0.5), 1.0, 1)
        self.assertEqual(calls_2, [(0.0, 1.0), (0.25, 1.75)])
        # On nonlinear f(t, y) = t^2 + y^2, midpoint RK2 and Heun's method differ numerically
        f_nl = lambda t, y: t * t + y * y  # noqa: E731
        r2_nl = rk2(f_nl, (0.0, 0.5), 1.0, 1)
        heun_nl = 1.0 + 0.25 * (f_nl(0.0, 1.0) + f_nl(0.5, 1.0 + 0.5 * f_nl(0.0, 1.0)))
        self.assertNotAlmostEqual(float(r2_nl.y[-1]), heun_nl, places=3)

        # RK4: k1=3, y2=1.75 at 0.25 -> k2=5.75, y3=1+0.25*5.75=2.4375 at 0.25 ->
        # k3=7.8125, y4=1+0.5*7.8125=4.90625 at 0.5
        f_4, calls_4 = make_recorder()
        rk4(f_4, (0.0, 0.5), 1.0, 1)
        self.assertEqual(
            calls_4,
            [(0.0, 1.0), (0.25, 1.75), (0.25, 2.4375), (0.5, 4.90625)],
        )

    def test_callback_isolation_and_reused_mutable_derivative_buffer(self) -> None:
        retained: list[np.ndarray] = []
        shared_buf = np.zeros(2, dtype=np.float64)

        def f_evil(t: float, y: np.ndarray) -> np.ndarray:
            self.assertFalse(y.flags.writeable)
            # Deliberately re-enable writeability and corrupt snapshot
            y.flags.writeable = True
            y[:] = -999.0
            retained.append(y)
            # Reuse same mutable output buffer on every call
            shared_buf[0] = 1.0 + t
            shared_buf[1] = 2.0
            return shared_buf

        res = rk4(f_evil, (0.0, 1.0), np.array([0.0, 0.0]), 4)
        self.assertTrue(res.success)
        # Exact solution of y0' = 1 + t, y1' = 2 on [0, 1] is [1.5, 2.0]
        np.testing.assert_allclose(res.y[-1], [1.5, 2.0], atol=1e-13)
        # Earlier trajectory rows were never corrupted by retained snapshots
        np.testing.assert_array_equal(res.y[0], [0.0, 0.0])

    def test_callback_exception_identity_preserved(self) -> None:
        class CustomUserError(RuntimeError):
            pass

        for exc in (
            OverflowError("user overflow"),
            FloatingPointError("user fpe"),
            ValueError("user val"),
            StopIteration("user stop"),
            CustomUserError("custom"),
            NumerionValidationError("user numerion error"),
        ):

            def f_boom(t: float, y: float, _e: Exception = exc) -> float:
                raise _e

            for fn in (euler, rk2, rk4):
                with self.assertRaises(type(exc)) as ctx:
                    fn(f_boom, (0.0, 1.0), 1.0, 2)
                self.assertIs(ctx.exception, exc)


class TestODEFailureSemanticsAndValidation(unittest.TestCase):
    """Sections 11, 12, 13, 20, 29: Zero-length, validation, guards, and valid-prefix failures."""

    def test_zero_length_interval_contract_and_validation(self) -> None:
        called = False

        def f_no_call(t: float, y: object) -> float:
            nonlocal called
            called = True
            return 0.0

        for fn in (euler, rk2, rk4):
            r_s = fn(f_no_call, (2.5, 2.5), 7.0, 10)
            self.assertFalse(called)
            self.assertIsInstance(r_s, ODEResult)
            self.assertTrue(r_s.success)
            self.assertEqual(r_s.steps_taken, 0)
            self.assertEqual(r_s.function_evaluations, 0)
            self.assertEqual(r_s.step_size, 0.0)
            self.assertEqual(r_s.termination_reason, ODETerminationReason.ZERO_LENGTH_INTERVAL)
            self.assertEqual(r_s.t.shape, (1,))
            self.assertEqual(r_s.y.shape, (1,))
            self.assertEqual(float(r_s.t[0]), 2.5)
            self.assertEqual(float(r_s.y[0]), 7.0)

            r_v = fn(f_no_call, (2.5, 2.5), [1.0, 2.0], 10)
            self.assertEqual(r_v.y.shape, (1, 2))
            np.testing.assert_array_equal(r_v.y[0], [1.0, 2.0])

            # Invalid n_steps or exceeded guard must still fail on zero-length interval
            with self.assertRaises(NumerionValidationError):
                fn(f_no_call, (0.0, 0.0), 1.0, 0)
            with self.assertRaises(NumerionValidationError):
                fn(f_no_call, (0.0, 0.0), 1.0, 10, max_steps=5)
            with self.assertRaises(NumerionValidationError):
                fn(f_no_call, (0.0, 0.0), [1.0, 2.0], 10, max_trajectory_elements=10)

    def test_input_and_derivative_validation_and_resource_guards(self) -> None:
        with self.assertRaises(TypeError):
            euler(123, (0.0, 1.0), 1.0, 2)  # type: ignore[arg-type]
        bad_y0s = (
            True,
            1 + 2j,
            "1.0",
            np.timedelta64(1, "s"),
            np.array([object()], dtype=object),
        )
        for bad_y0 in bad_y0s:
            with self.assertRaises(TypeError):
                euler(lambda t, y: y, (0.0, 1.0), bad_y0, 2)
        for bad_shape in ([], [[1.0, 2.0]], [[1.0], [2.0, 3.0]]):
            with self.assertRaises(NumerionValidationError):
                euler(lambda t, y: y, (0.0, 1.0), bad_shape, 2)
        with self.assertRaises(TypeError):
            euler(lambda t, y: y, (0.0, 1.0), 1.0, True)  # type: ignore[arg-type]
        with self.assertRaises(NumerionNumericalError):
            euler(lambda t, y: y, (0.0, 1.0), 10**400, 2)

        # Resource guard boundaries: (n_steps + 1) * (dim + 1)
        # For dim=2, n=4 -> (4+1)*(2+1) = 15
        res_ok = euler(
            lambda t, y: np.zeros(2),
            (0.0, 1.0),
            [0.0, 0.0],
            4,
            max_trajectory_elements=15,
        )
        self.assertTrue(res_ok.success)
        with self.assertRaises(NumerionValidationError):
            euler(lambda t, y: np.zeros(2), (0.0, 1.0), [0.0, 0.0], 4, max_trajectory_elements=14)

        # Scalar derivative rejects length-1 vector; vector derivative rejects scalar or wrong shape
        with self.assertRaises(NumerionValidationError):
            euler(lambda t, y: np.array([1.0]), (0.0, 1.0), 1.0, 2)
        with self.assertRaises(NumerionValidationError):
            euler(lambda t, y: 1.0, (0.0, 1.0), [1.0], 2)
        with self.assertRaises(NumerionValidationError):
            euler(lambda t, y: np.array([1.0, 2.0]), (0.0, 1.0), [1.0], 2)
        with self.assertRaises(NumerionValidationError):
            euler(lambda t, y: [1.0, 2.0], (0.0, 1.0), [1.0], 2)
        self.assertEqual(ODETerminationReason.COMPLETED.value, "completed")
        self.assertEqual(ODETerminationReason.ZERO_LENGTH_INTERVAL.value, "zero_length_interval")
        self.assertEqual(ODETerminationReason.NON_FINITE_DERIVATIVE.value, "non_finite_derivative")
        self.assertEqual(ODETerminationReason.NON_FINITE_STATE.value, "non_finite_state")
        with self.assertRaises(TypeError):
            euler(lambda t, y: True, (0.0, 1.0), 1.0, 2)
        with self.assertRaises(NumerionNumericalError):
            euler(lambda t, y: 10**400, (0.0, 1.0), 1.0, 2)

    def test_rk4_nonfinite_derivative_at_every_stage_and_valid_prefix(self) -> None:
        # Fail at stage 1, 2, 3, or 4 on step 2 (0-indexed step 1) of a 5-step solve
        for fail_stage in (1, 2, 3, 4):
            count = 0

            def f_fail(t: float, y: float, _fs: int = fail_stage) -> float:
                nonlocal count
                count += 1
                if count == 4 + _fs:
                    return math.nan
                return 1.0

            res = rk4(f_fail, (0.0, 5.0), 0.0, 5)
            self.assertFalse(res.success)
            self.assertEqual(res.termination_reason, ODETerminationReason.NON_FINITE_DERIVATIVE)
            self.assertEqual(res.steps_taken, 1)
            self.assertEqual(res.function_evaluations, 4 + fail_stage)
            self.assertEqual(res.t.shape, (2,))
            self.assertEqual(res.y.shape, (2,))
            self.assertAlmostEqual(float(res.y[1]), 1.0, places=14)
            # Prefix must own its minimal allocation (not a view of 6-element buffer)
            self.assertIsNone(res.y.base)
            self.assertIsNone(res.t.base)

    def test_nonfinite_stage_state_stops_before_callback(self) -> None:
        # Stage-2 state y2 = y0 + (dt/2)*k1 overflows -> k2 must NEVER be invoked!
        calls = 0

        def f_huge(t: float, y: float) -> float:
            nonlocal calls
            calls += 1
            return 1e308

        res = rk4(f_huge, (0.0, 4.0), 1e308, 1)
        self.assertFalse(res.success)
        self.assertEqual(res.termination_reason, ODETerminationReason.NON_FINITE_STATE)
        self.assertEqual(res.steps_taken, 0)
        self.assertEqual(res.function_evaluations, 1)
        self.assertEqual(calls, 1)
        self.assertEqual(res.t.shape, (1,))
        self.assertEqual(res.y.shape, (1,))


if __name__ == "__main__":
    unittest.main()
