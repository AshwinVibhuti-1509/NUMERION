"""Property-based and mathematical invariant tests for NUMERION (M01 + M02 + M02-R1).

Separates:
- Well-resolved grids suitable for exactness properties (using exact Fraction
  oracles to avoid cancellation in the test oracle itself).
- Intentionally challenging / distorted grids suitable for numerical-failure
  properties (NU-D017 / NU-D021).
- M02 linear algebra factorization/solve backward stability, reusable-factor
  multi-RHS consistency, barycentric polynomial reproduction, and
  scalar/batch/permutation interpolation consistency (M02-R1).
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

import numpy as np

from numerion import (
    BarycentricInterpolator,
    NumerionNumericalError,
    ODETerminationReason,
    TerminationReason,
    absolute_error,
    bisect,
    estimate_convergence_order,
    euler,
    gaussian_solve,
    lu_factor,
    lu_solve,
    newton,
    relative_error,
    rk2,
    rk4,
    secant,
    simpson,
    trapezoidal,
)

try:
    from hypothesis import assume, given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - sandbox without hypothesis
    HAS_HYPOTHESIS = False


def _exact_cubic_integral(a: float, b: float, c0: float, c1: float, c2: float, c3: float) -> float:
    fa, fb = Fraction(a), Fraction(b)
    fc0, fc1, fc2, fc3 = Fraction(c0), Fraction(c1), Fraction(c2), Fraction(c3)

    def anti(x: Fraction) -> Fraction:
        return fc0 * x + fc1 * x**2 / 2 + fc2 * x**3 / 3 + fc3 * x**4 / 4

    return float(anti(fb) - anti(fa))


class TestDeterministicInvariants(unittest.TestCase):
    def test_bisect_enclosure_and_sign_invariants(self) -> None:
        rng = random.Random(20260401)
        for _ in range(40):
            root_true = rng.uniform(-50.0, 50.0)
            a = root_true - rng.uniform(0.5, 25.0)
            b = root_true + rng.uniform(0.5, 25.0)
            res = bisect(lambda x, r=root_true: x - r, a, b, atol=1e-12, rtol=1e-12)
            self.assertTrue(res.converged)
            assert res.root is not None
            assert res.bracket is not None
            assert res.candidate_enclosure is not None
            lo, hi = res.bracket
            self.assertLessEqual(lo, res.root)
            self.assertLessEqual(res.root, hi)
            self.assertLessEqual(abs(res.root - root_true), res.candidate_enclosure + 1e-12)
            self.assertEqual(res.residual, res.root - root_true)

    def test_quadrature_linearity_and_reversal_invariants(self) -> None:
        rng = random.Random(20260402)
        f = lambda x: math.sin(x) + 0.5 * x * x  # noqa: E731
        g = lambda x: math.cos(x) - 0.25 * x  # noqa: E731

        for _ in range(25):
            a = rng.uniform(-3.0, 3.0)
            b = a + rng.choice([-1.0, 1.0]) * rng.uniform(0.1, 3.0)
            alpha = rng.uniform(-5.0, 5.0)
            beta = rng.uniform(-5.0, 5.0)
            n = 2 * rng.randint(2, 20)

            for rule in (trapezoidal, simpson):
                lhs = rule(lambda x, al=alpha, be=beta: al * f(x) + be * g(x), a, b, n).value
                rhs = alpha * rule(f, a, b, n).value + beta * rule(g, a, b, n).value
                self.assertAlmostEqual(lhs, rhs, places=11)

                rev = rule(f, b, a, n).value
                fwd = rule(f, a, b, n).value
                self.assertAlmostEqual(fwd, -rev, places=11)

    def test_convergence_order_scale_invariance(self) -> None:
        hs = [0.4, 0.2, 0.1, 0.05]
        for p_true in (1.0, 2.0, 4.0):
            base_errors = [h**p_true for h in hs]
            scaled_errors = [1e-100 * e for e in base_errors]
            for ob, os_ in zip(
                estimate_convergence_order(hs, base_errors),
                estimate_convergence_order(hs, scaled_errors),
                strict=True,
            ):
                assert ob is not None and os_ is not None
                self.assertAlmostEqual(ob, p_true, places=11)
                self.assertAlmostEqual(os_, p_true, places=11)

    def test_newton_and_secant_linear_exactness(self) -> None:
        rng = random.Random(20260403)
        for _ in range(25):
            slope = rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 10.0)
            r = rng.uniform(-20.0, 20.0)
            x0 = r + rng.uniform(1.0, 5.0)
            x1 = r - rng.uniform(1.0, 5.0)
            f = lambda x, m=slope, r_=r: m * (x - r_)  # noqa: E731
            df = lambda x, m=slope: m  # noqa: E731

            rn = newton(f, df, x0, atol=1e-12, rtol=1e-12)
            rs = secant(f, x0, x1, atol=1e-12, rtol=1e-12)
            self.assertTrue(rn.converged and rs.converged)
            assert rn.root is not None and rs.root is not None
            self.assertAlmostEqual(rn.root, r, places=10)
            self.assertAlmostEqual(rs.root, r, places=10)
            self.assertIn(
                rn.termination_reason,
                (TerminationReason.COMPUTED_ZERO, TerminationReason.TOLERANCE_MET),
            )

    def test_error_symmetry_and_zero_identities(self) -> None:
        for a, b in ((1.0, 2.5), (-3.0, 4.0), (1e-50, 2e-50)):
            self.assertEqual(absolute_error(a, b), absolute_error(b, a))
            self.assertEqual(absolute_error(a, a), 0.0)
            self.assertEqual(relative_error(a, a), 0.0)


@unittest.skipUnless(HAS_HYPOTHESIS, "hypothesis is not installed in this environment")
class TestHypothesisProperties(unittest.TestCase):
    if not HAS_HYPOTHESIS:

        def test_hypothesis_suite_requires_optional_dependency(self) -> None:
            self.skipTest("hypothesis is not installed in this environment")

    else:

        @settings(max_examples=50, deadline=None)
        @given(
            root=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
            left_span=st.floats(
                min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False
            ),
            right_span=st.floats(
                min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False
            ),
        )
        def test_bisect_finds_linear_root(
            self, root: float, left_span: float, right_span: float
        ) -> None:
            res = bisect(lambda x: x - root, root - left_span, root + right_span)
            self.assertTrue(res.converged)
            assert res.root is not None and res.candidate_enclosure is not None
            self.assertLessEqual(abs(res.root - root), res.candidate_enclosure + 1e-10)

        @settings(max_examples=50, deadline=None)
        @given(
            a=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            span=st.floats(min_value=1e-3, max_value=50.0, allow_nan=False, allow_infinity=False),
            reverse=st.booleans(),
            c0=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            c1=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            c2=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            c3=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        )
        def test_simpson_cubic_exactness_well_resolved_grid(
            self,
            a: float,
            span: float,
            reverse: bool,
            c0: float,
            c1: float,
            c2: float,
            c3: float,
        ) -> None:
            b = a - span if reverse else a + span
            assume(abs(b - a) >= 1e-4 * max(1.0, abs(a), abs(b)))
            f = lambda x: ((c3 * x + c2) * x + c1) * x + c0  # noqa: E731
            exact = _exact_cubic_integral(a, b, c0, c1, c2, c3)
            res = simpson(f, a, b, 4)
            max_x = max(abs(a), abs(b))
            poly_mag = max(abs(c0), abs(c1) * max_x, abs(c3) * max_x**3)
            scale = max(1.0, abs(exact), abs(b - a) * poly_mag)
            self.assertLessEqual(abs(res.value - exact), 1e-9 * scale)

        @settings(max_examples=30, deadline=None)
        @given(
            a=st.floats(min_value=1.0, max_value=1e8, allow_nan=False, allow_infinity=False),
        )
        def test_adjacent_float_grid_rejected_for_n4(self, a: float) -> None:
            b = math.nextafter(a, math.inf)
            with self.assertRaises(NumerionNumericalError):
                simpson(lambda x: 1.0, a, b, 4)

        @settings(max_examples=40, deadline=None)
        @given(
            n=st.integers(min_value=2, max_value=6),
            seed=st.integers(min_value=0, max_value=100_000),
        )
        def test_lu_factorization_and_solve_backward_stability(self, n: int, seed: int) -> None:
            rng = np.random.default_rng(seed)
            # Diagonally dominant shift guarantees non-singularity and well-conditioning
            A = rng.uniform(-5.0, 5.0, size=(n, n)) + (5.0 * n) * np.eye(n)
            b = rng.uniform(-10.0, 10.0, size=n)

            fac = lu_factor(A)
            rec_err = float(np.max(np.abs(A[fac.pivots, :] - fac.L @ fac.U)))
            self.assertLessEqual(rec_err, 1e-12 * fac.matrix_inf_norm)

            res = gaussian_solve(A, b)
            assert isinstance(res.normalized_backward_error, float)
            self.assertLessEqual(res.normalized_backward_error, 1e-13)

        @settings(max_examples=40, deadline=None)
        @given(
            c0=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            c1=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            c2=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            c3=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            t=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        )
        def test_barycentric_cubic_reproduction_on_chebyshev_nodes(
            self, c0: float, c1: float, c2: float, c3: float, t: float
        ) -> None:
            k = np.arange(5)
            nodes = np.cos((2 * k + 1) * np.pi / 10)
            poly = lambda x: ((c3 * x + c2) * x + c1) * x + c0  # noqa: E731
            values = np.array([poly(float(xj)) for xj in nodes])
            interp = BarycentricInterpolator(nodes, values)

            # Exact node reproduction
            for xj, yj in zip(nodes, values, strict=True):
                self.assertEqual(float(interp(float(xj))), float(yj))

            # Interior reproduction
            d_min, d_max = interp.domain
            q = d_min + t * (d_max - d_min)
            scale = max(1.0, abs(c0) + abs(c1) + abs(c2) + abs(c3))
            self.assertLessEqual(abs(float(interp(q)) - poly(q)), 1e-11 * scale)

        @settings(max_examples=40, deadline=None)
        @given(
            qs=st.lists(
                st.floats(min_value=-1e-14, max_value=1e-14, allow_nan=False, allow_infinity=False),
                min_size=1,
                max_size=6,
            ),
            include_extreme=st.booleans(),
        )
        def test_barycentric_scalar_batch_and_permutation_consistency(
            self, qs: list[float], include_extreme: bool
        ) -> None:
            """NU-D029 invariant: scalar, batch, permuted, and extreme-mixed queries agree."""
            nodes = [-1e308, 0.0, 1e-14, 1e308]
            values = [0.0, 0.0, 1.0, 0.0]
            interp = BarycentricInterpolator(nodes, values)

            scalars = [float(interp(q)) for q in qs]
            batch_vals = interp(qs)
            assert isinstance(batch_vals, np.ndarray)
            np.testing.assert_array_equal(batch_vals, np.array(scalars, dtype=np.float64))

            rev_vals = interp(list(reversed(qs)))
            assert isinstance(rev_vals, np.ndarray)
            np.testing.assert_array_equal(rev_vals, np.array(list(reversed(scalars))))

            if include_extreme:
                mixed = [*qs, 1e308, -1e308, 0.0]
                mixed_vals = interp(mixed)
                assert isinstance(mixed_vals, np.ndarray)
                np.testing.assert_array_equal(
                    mixed_vals[: len(qs)], np.array(scalars, dtype=np.float64)
                )
                self.assertEqual(float(mixed_vals[-3]), 0.0)
                self.assertEqual(float(mixed_vals[-2]), 0.0)
                self.assertEqual(float(mixed_vals[-1]), 0.0)

        @settings(max_examples=40, deadline=None)
        @given(
            n=st.integers(min_value=2, max_value=6),
            k=st.integers(min_value=1, max_value=4),
            seed=st.integers(min_value=0, max_value=100_000),
            scale_exp=st.integers(min_value=-100, max_value=100),
        )
        def test_lu_reusable_factor_multi_rhs_consistency(
            self, n: int, k: int, seed: int, scale_exp: int
        ) -> None:
            """NU-D026/D-06 invariant: reusable LU agrees across 1D/2D RHS and uniform scaling."""
            rng = np.random.default_rng(seed)
            scale = math.ldexp(1.0, scale_exp)
            A = (rng.uniform(-3.0, 3.0, size=(n, n)) + (4.0 * n) * np.eye(n)) * scale
            B = rng.uniform(-5.0, 5.0, size=(n, k)) * scale

            fac = lu_factor(A)
            res_2d = lu_solve(fac, B, A=A)
            assert isinstance(res_2d.normalized_backward_error, np.ndarray)
            self.assertTrue(bool(np.all(res_2d.normalized_backward_error <= 1e-13)))

            for col in range(k):
                res_1d = lu_solve(fac, B[:, col], A=A)
                res_direct = gaussian_solve(A, B[:, col])
                np.testing.assert_allclose(
                    res_1d.solution, res_2d.solution[:, col], rtol=1e-13, atol=1e-13
                )
                np.testing.assert_allclose(
                    res_1d.solution, res_direct.solution, rtol=1e-13, atol=1e-13
                )

        @settings(max_examples=40, deadline=None)
        @given(
            t0=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
            span=st.floats(min_value=1e-2, max_value=20.0, allow_nan=False, allow_infinity=False),
            reverse=st.booleans(),
            y0=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            c=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            n_steps=st.integers(min_value=1, max_value=25),
        )
        def test_ode_constant_and_zero_derivative_invariants(
            self,
            t0: float,
            span: float,
            reverse: bool,
            y0: float,
            c: float,
            n_steps: int,
        ) -> None:
            """M03 invariant: constant/zero derivatives integrate accurately on resolved grids."""
            assume(c == 0.0 or abs(c) >= 1e-100)
            assume(y0 == 0.0 or abs(y0) >= 1e-100)
            t1 = t0 - span if reverse else t0 + span
            exact = y0 + c * (t1 - t0)
            scale = max(1.0, abs(y0), abs(c * (t1 - t0)))
            for fn in (euler, rk2, rk4):
                r_zero = fn(lambda t, y: 0.0, (t0, t1), y0, n_steps)
                self.assertTrue(r_zero.success)
                np.testing.assert_array_equal(r_zero.y, np.full(n_steps + 1, y0))

                r_const = fn(lambda t, y: c, (t0, t1), y0, n_steps)
                self.assertTrue(r_const.success)
                self.assertEqual(float(r_const.t[0]), t0)
                self.assertEqual(float(r_const.t[-1]), t1)
                self.assertLessEqual(abs(float(r_const.y[-1]) - exact), 1e-11 * scale)

        @settings(max_examples=40, deadline=None)
        @given(
            dim=st.integers(min_value=1, max_value=4),
            n_steps=st.integers(min_value=1, max_value=20),
            seed=st.integers(min_value=0, max_value=100_000),
        )
        def test_ode_trajectory_eval_count_and_ownership_invariants(
            self, dim: int, n_steps: int, seed: int
        ) -> None:
            """M03 invariant: exact eval counters, caller non-mutation, and read-only ownership."""
            rng = np.random.default_rng(seed)
            y0 = rng.uniform(-5.0, 5.0, size=dim)
            y0_orig = y0.copy()
            for fn, mult in ((euler, 1), (rk2, 2), (rk4, 4)):
                res = fn(lambda t, y: -0.5 * y, (0.0, 1.0), y0, n_steps)
                self.assertTrue(res.success)
                self.assertEqual(res.termination_reason, ODETerminationReason.COMPLETED)
                self.assertEqual(res.steps_taken, n_steps)
                self.assertEqual(res.function_evaluations, n_steps * mult)
                self.assertEqual(res.t.shape, (n_steps + 1,))
                self.assertEqual(res.y.shape, (n_steps + 1, dim))
                self.assertFalse(res.t.flags.writeable)
                self.assertFalse(res.y.flags.writeable)
                np.testing.assert_array_equal(y0, y0_orig)

        @settings(max_examples=40, deadline=None)
        @given(
            y0=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            y1=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            lam0=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
            lam1=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
            n_steps=st.integers(min_value=1, max_value=20),
        )
        def test_ode_scalar_vs_length_one_vector_and_component_independence(
            self, y0: float, y1: float, lam0: float, lam1: float, n_steps: int
        ) -> None:
            """M03 invariant: scalar matches 1D vector and independent components decouple."""
            for val in (y0, y1, lam0, lam1):
                assume(val == 0.0 or abs(val) >= 1e-100)
            for fn in (euler, rk2, rk4):
                rs0 = fn(lambda t, y: lam0 * y, (0.0, 1.0), y0, n_steps)
                rv1 = fn(lambda t, y: np.array([lam0 * y[0]]), (0.0, 1.0), [y0], n_steps)
                self.assertEqual(rs0.y.shape, (n_steps + 1,))
                self.assertEqual(rv1.y.shape, (n_steps + 1, 1))
                np.testing.assert_allclose(rs0.y, rv1.y[:, 0], rtol=1e-13, atol=1e-13)

                rs1 = fn(lambda t, y: lam1 * y, (0.0, 1.0), y1, n_steps)
                rv2 = fn(
                    lambda t, y: np.array([lam0 * y[0], lam1 * y[1]]),
                    (0.0, 1.0),
                    [y0, y1],
                    n_steps,
                )
                np.testing.assert_allclose(rs0.y, rv2.y[:, 0], rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(rs1.y, rv2.y[:, 1], rtol=1e-13, atol=1e-13)

        @settings(max_examples=40, deadline=None)
        @given(
            t0=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            span=st.floats(min_value=1e-2, max_value=10.0, allow_nan=False, allow_infinity=False),
            y0=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
            c=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            n_steps=st.integers(min_value=1, max_value=20),
        )
        def test_ode_forward_backward_constant_recovery(
            self, t0: float, span: float, y0: float, c: float, n_steps: int
        ) -> None:
            """M03 invariant: backward integration recovers y0 for constant derivatives."""
            assume(c == 0.0 or abs(c) >= 1e-100)
            assume(y0 == 0.0 or abs(y0) >= 1e-100)
            t1 = t0 + span
            scale = max(1.0, abs(y0), abs(c * span))
            for fn in (euler, rk2, rk4):
                fwd = fn(lambda t, y: c, (t0, t1), y0, n_steps)
                bwd = fn(lambda t, y: c, (t1, t0), float(fwd.y[-1]), n_steps)
                self.assertLessEqual(abs(float(bwd.y[-1]) - y0), 1e-11 * scale)

        @settings(max_examples=40, deadline=None)
        @given(
            lam=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
            h=st.floats(min_value=0.01, max_value=0.25, allow_nan=False, allow_infinity=False),
            y0=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            n_steps=st.integers(min_value=1, max_value=10),
        )
        def test_ode_linear_amplification_factor_consistency(
            self, lam: float, h: float, y0: float, n_steps: int
        ) -> None:
            """M03 invariant: linear scalar test equation matches R(z)^n * y0."""
            assume(y0 == 0.0 or abs(y0) >= 1e-100)
            assume(lam == 0.0 or abs(lam) >= 1e-100)
            z = h * lam
            t1 = h * n_steps
            r_e_amp = 1.0 + z
            r_2_amp = 1.0 + z + 0.5 * z * z
            r_4_amp = 1.0 + z + 0.5 * z * z + (z**3) / 6.0 + (z**4) / 24.0
            for fn, amp in ((euler, r_e_amp), (rk2, r_2_amp), (rk4, r_4_amp)):
                res = fn(lambda t, y: lam * y, (0.0, t1), y0, n_steps)
                expected = (amp**n_steps) * y0
                scale = max(1.0, abs(expected), abs(y0))
                self.assertLessEqual(abs(float(res.y[-1]) - expected), 1e-11 * scale)


if __name__ == "__main__":
    unittest.main()
