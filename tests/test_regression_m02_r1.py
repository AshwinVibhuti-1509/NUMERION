"""Adversarial regression suite for NUMERION-M02-R1 supervisory findings (NU-D026 .. NU-D031).

Converts every concrete supervisor counterexample into executable tests backed
by independent exact rational (``fractions.Fraction``) or high-precision
references, plus boundary, shape, residual/backward-error, and NumPy
error-state preservation tests.
"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

import numpy as np

from numerion import (
    BarycentricInterpolator,
    NumerionNumericalError,
    SingularMatrixError,
    backward_substitute,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
    normalized_backward_error,
    residual,
)

_DBL_MIN = float(sys.float_info.min)


def _exact_rational_lagrange(nodes: list[float], values: list[float], x: float) -> Fraction:
    """Exact direct Lagrange interpolation oracle in Q over binary64 operands."""
    fnodes = [Fraction(v) for v in nodes]
    fvals = [Fraction(v) for v in values]
    fx = Fraction(x)
    for xj, yj in zip(fnodes, fvals, strict=True):
        if fx == xj:
            return yj
    total = Fraction(0)
    n = len(fnodes)
    for j in range(n):
        num = Fraction(1)
        den = Fraction(1)
        for k in range(n):
            if k != j:
                num *= fx - fnodes[k]
                den *= fnodes[j] - fnodes[k]
        total += fvals[j] * (num / den)
    return total


def _exact_rational_solve_2x2(A: list[list[float]], b: list[float]) -> list[Fraction]:
    a00, a01 = Fraction(A[0][0]), Fraction(A[0][1])
    a10, a11 = Fraction(A[1][0]), Fraction(A[1][1])
    b0, b1 = Fraction(b[0]), Fraction(b[1])
    det = a00 * a11 - a01 * a10
    return [(b0 * a11 - a01 * b1) / det, (a00 * b1 - b0 * a10) / det]


class TestNUD026LUMultiplierRepresentation(unittest.TestCase):
    def test_supervisor_counterexample_a_rejected_in_factor_and_solve(self) -> None:
        A = [[1e300, 0.0], [1e-300, 1e-300]]
        b = [1e300, 0.0]
        # Exact rational oracle confirms true solution is [1, -1]
        x_exact = _exact_rational_solve_2x2(A, b)
        self.assertEqual(x_exact, [Fraction(1), Fraction(-1)])

        with self.assertRaises(NumerionNumericalError):
            lu_factor(A)
        with self.assertRaises(NumerionNumericalError):
            gaussian_solve(A, b)
        with self.assertRaises(NumerionNumericalError):
            gaussian_solve(A, [[1e300, 0.0], [0.0, 1e-300]])

    def test_supervisor_counterexample_b_subnormal_multiplier_rejected(self) -> None:
        A = [[1e308, 0.0], [1e-15, 1e-15]]
        b = [1e308, 0.0]
        x_exact = _exact_rational_solve_2x2(A, b)
        self.assertEqual(x_exact, [Fraction(1), Fraction(-1)])

        with self.assertRaises(NumerionNumericalError):
            lu_factor(A)
        with self.assertRaises(NumerionNumericalError):
            gaussian_solve(A, b)

    def test_historical_mixed_scale_counterexample_rejected(self) -> None:
        A = [[1e300, 1e300], [1e-300, 2e-300]]
        with self.assertRaises(NumerionNumericalError):
            lu_factor(A)

    def test_subnormal_multiplier_boundary(self) -> None:
        # Multiplier just below DBL_MIN -> rejected
        sub_below = math.nextafter(_DBL_MIN, 0.0)
        with self.assertRaises(NumerionNumericalError):
            lu_factor([[1.0, 0.0], [sub_below, 1.0]])

        # Multiplier equal to DBL_MIN -> normal, accepted and reusable
        fac = lu_factor([[1.0, 0.0], [_DBL_MIN, 1.0]])
        self.assertEqual(float(fac.L[1, 0]), _DBL_MIN)
        r1 = lu_solve(fac, [1.0, 0.0], A=[[1.0, 0.0], [_DBL_MIN, 1.0]])
        r2 = lu_solve(fac, [1e308, 0.0], A=[[1.0, 0.0], [_DBL_MIN, 1.0]])
        self.assertAlmostEqual(float(r1.solution[1]), -_DBL_MIN, places=15)
        self.assertTrue(math.isfinite(float(r2.solution[1])))

    def test_exact_zero_subdiagonal_preserved_and_reusable(self) -> None:
        A = [[1e300, 0.0], [0.0, 1e-300]]
        fac = lu_factor(A)
        self.assertEqual(float(fac.L[1, 0]), 0.0)
        r_vec = lu_solve(fac, [1e300, 1e-300], A=A)
        np.testing.assert_array_equal(r_vec.solution, np.array([1.0, 1.0]))
        r_mat = lu_solve(fac, [[1e300, 2e300], [1e-300, -3e-300]], A=A)
        np.testing.assert_array_equal(r_mat.solution, np.array([[1.0, 2.0], [1.0, -3.0]]))

    def test_uniformly_small_and_subnormal_matrices_preserved(self) -> None:
        for scale in (1e-300, 2.0**-1040):
            A = scale * np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.float64)
            b = scale * np.array([3.0, 4.0], dtype=np.float64)
            fac = lu_factor(A)
            res = lu_solve(fac, b, A=A)
            np.testing.assert_allclose(res.solution, np.array([1.0, 1.0]), rtol=1e-8)

    def test_late_row_swap_reconstruction(self) -> None:
        A = np.array([[2.0, 1.0, 1.0], [4.0, 2.0, 3.0], [2.0, 3.0, 1.0]], dtype=np.float64)
        fac = lu_factor(A)
        np.testing.assert_allclose(A[fac.pivots, :], fac.L @ fac.U, atol=1e-14)
        B = np.array([[4.0, 1.0], [9.0, 2.0], [6.0, 3.0]], dtype=np.float64)
        res = lu_solve(fac, B, A=A)
        np.testing.assert_allclose(res.solution[:, 0], np.ones(3), atol=1e-13)


class TestNUD027TriangularSubstitution(unittest.TestCase):
    def test_supervisor_backward_and_forward_counterexamples(self) -> None:
        u = math.ulp(0.0)
        U = [[u, u], [0.0, 1.0]]
        xb = backward_substitute(U, [0.0, 0.5])
        np.testing.assert_array_equal(xb, np.array([-0.5, 0.5]))

        L = [[1.0, 0.0], [u, u]]
        xf = forward_substitute(L, [0.5, 0.0])
        np.testing.assert_array_equal(xf, np.array([0.5, -0.5]))

    def test_2d_rhs_and_caller_non_mutation(self) -> None:
        u = math.ulp(0.0)
        U = np.array([[u, u], [0.0, 1.0]], dtype=np.float64)
        B = np.array([[0.0, u], [0.5, -0.5]], dtype=np.float64)
        U_orig, B_orig = U.copy(), B.copy()
        X = backward_substitute(U, B)
        np.testing.assert_array_equal(U, U_orig)
        np.testing.assert_array_equal(B, B_orig)
        np.testing.assert_array_equal(X, np.array([[-0.5, 1.5], [0.5, -0.5]]))
        self.assertTrue(X.flags.writeable)
        self.assertFalse(np.shares_memory(X, B))

    def test_multiple_and_opposite_sign_terms_cancellation(self) -> None:
        u = math.ulp(0.0)
        # Row 0: u*x0 + u*x1 - u*x2 = 0 with x1=0.5, x2=0.25 => x0 = -0.25
        U = [[u, u, -u], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        x = backward_substitute(U, [0.0, 0.5, 0.25])
        np.testing.assert_array_equal(x, np.array([-0.25, 0.5, 0.25]))

        # Leading cancellation exposing a deferred small term: 1e300 - 1e300 + 1e-300
        L = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1e300, 1e300, 1e-300]]
        y = forward_substitute(L, [1.0, 1.0, 1e-300])
        np.testing.assert_array_equal(y, np.array([1.0, 1.0, 1.0]))

    def test_very_large_diagonal_and_unit_diagonal_and_overflow(self) -> None:
        # Very large diagonal with legitimate final-result underflow
        x_under = backward_substitute([[1e308]], [1e-300])
        self.assertEqual(float(x_under[0]), 0.0)

        # Unit-diagonal forward substitution with extreme off-diagonal
        L = [[1.0, 0.0], [1e-300, 1.0]]
        y = forward_substitute(L, [1e300, 2.0], unit_diagonal=True)
        np.testing.assert_allclose(y, np.array([1e300, 1.0]), rtol=1e-14)

        # Unrepresentable final overflow raises NumerionNumericalError
        with self.assertRaises(NumerionNumericalError):
            backward_substitute([[1e-300]], [1e300])

    def test_zero_products_and_normal_boundary(self) -> None:
        L = [[1.0, 0.0], [0.0, _DBL_MIN]]
        y = forward_substitute(L, [1e308, _DBL_MIN])
        np.testing.assert_array_equal(y, np.array([1e308, 1.0]))


class TestNUD028BarycentricEvaluation(unittest.TestCase):
    def test_supervisor_identity_counterexample_and_reversed_and_negative(self) -> None:
        p = BarycentricInterpolator([0.0, 1e308], [0.0, 1e308])
        val = float(p(1e-100))
        exact = float(_exact_rational_lagrange([0.0, 1e308], [0.0, 1e308], 1e-100))
        self.assertTrue(math.isclose(val, exact, rel_tol=1e-15, abs_tol=0.0))

        # Reversed node order
        p_rev = BarycentricInterpolator([1e308, 0.0], [1e308, 0.0])
        self.assertTrue(math.isclose(float(p_rev(1e-100)), exact, rel_tol=1e-15, abs_tol=0.0))

        # Negative function values
        p_neg = BarycentricInterpolator([0.0, 1e308], [0.0, -1e308])
        self.assertTrue(math.isclose(float(p_neg(1e-100)), -exact, rel_tol=1e-15, abs_tol=0.0))

    def test_subnormal_query_distance_and_exact_node_recovery(self) -> None:
        p = BarycentricInterpolator([0.0, 1e308], [0.0, 1e308])
        u = math.ulp(0.0)
        self.assertTrue(math.isclose(float(p(u)), u, rel_tol=1e-12, abs_tol=0.0))
        self.assertEqual(float(p(0.0)), 0.0)
        self.assertEqual(float(p(1e308)), 1e308)

    def test_numerator_overflow_despite_finite_quotient(self) -> None:
        # Constant polynomial f(x) = 1e300 on [-1, 1]: numerator would overflow if unscaled
        p = BarycentricInterpolator([-1.0, 0.0, 1.0], [1e300, 1e300, 1e300])
        val = float(p(0.25))
        self.assertTrue(math.isclose(val, 1e300, rel_tol=1e-14))

    def test_legitimate_final_result_underflow(self) -> None:
        p = BarycentricInterpolator([0.0, 1e200], [0.0, 1e-200])
        # Exact value at 1e-200 is 1e-600 -> legitimately underflows to 0.0
        self.assertEqual(float(p(1e-200)), 0.0)


class TestNUD029BatchIndependence(unittest.TestCase):
    def test_supervisor_batch_counterexamples_exact_match(self) -> None:
        nodes = [-1e308, 0.0, 1e-14, 1e308]
        values = [0.0, 0.0, 1.0, 0.0]
        p = BarycentricInterpolator(nodes, values)

        for q in (1e-18, 1e-16):
            exact = float(_exact_rational_lagrange(nodes, values, q))
            s = float(p(q))
            self.assertTrue(math.isclose(s, exact, rel_tol=1e-12, abs_tol=0.0))

            b_res = p([q, 1e308])
            assert isinstance(b_res, np.ndarray)
            self.assertEqual(float(b_res[0]), s)
            self.assertEqual(float(b_res[1]), 0.0)

    def test_permutation_duplicates_multidim_adjacent_and_chunk_boundaries(self) -> None:
        nodes = [-1e308, 0.0, 1e-14, 1e308]
        values = [0.0, 0.0, 1.0, 0.0]
        p = BarycentricInterpolator(nodes, values)

        q_adj = math.nextafter(0.0, 1.0)
        queries = [1e-18, 1e-16, 0.0, 1e-14, q_adj, 1e-18, 1e308, -1e308]
        expected = np.array([float(p(q)) for q in queries], dtype=np.float64)

        # Direct batch, reversed, single-element, and 2D multidimensional array
        np.testing.assert_array_equal(p(queries), expected)
        np.testing.assert_array_equal(p(list(reversed(queries))), expected[::-1])
        np.testing.assert_array_equal(p([1e-18]), np.array([expected[0]]))
        q_2d = np.array(queries, dtype=np.float64).reshape(2, 4)
        np.testing.assert_array_equal(p(q_2d), expected.reshape(2, 4))

        # Adjacent non-node coordinate must NOT falsely hit node 0.0
        exact_adj = float(_exact_rational_lagrange(nodes, values, q_adj))
        self.assertNotEqual(float(p(q_adj)), 0.0)
        self.assertTrue(math.isclose(float(p(q_adj)), exact_adj, rel_tol=1e-12))

        # Cross chunk boundary (chunk_size = 65536 // 4 = 16384)
        big_batch = np.full(16400, 1e-18, dtype=np.float64)
        big_batch[0] = 1e308
        big_batch[-1] = -1e308
        big_out = p(big_batch)
        assert isinstance(big_out, np.ndarray)
        self.assertEqual(float(big_out[0]), 0.0)
        self.assertEqual(float(big_out[-1]), 0.0)
        self.assertTrue(bool(np.all(big_out[1:-1] == expected[0])))


class TestNUD030ExactPivotThreshold(unittest.TestCase):
    def test_supervisor_boundary_counterexample_accepted(self) -> None:
        A = [[1.0 + 2.0**-52, 0.0], [0.0, 1.0]]
        tol = 1.0 - 2.0**-52
        # Exact Fraction check: 1 > (1 + 2^-52)*(1 - 2^-52) = 1 - 2^-104
        self.assertGreater(Fraction(1), Fraction(1.0 + 2.0**-52) * Fraction(tol))
        fac = lu_factor(A, singular_tol=tol)
        np.testing.assert_array_equal(np.diag(fac.U), np.array([1.0 + 2.0**-52, 1.0]))

    def test_below_at_and_above_threshold_with_fraction_oracle(self) -> None:
        u = math.ulp(0.0)
        cases = [
            (1.0 + 2.0**-52, 1.0 - 2.0**-52, 1.0),  # strictly above
            (2.0, 0.5, 1.0),  # exact equality -> rejected
            (2.0, 0.5, math.nextafter(1.0, math.inf)),  # strictly above
            (2.0, 0.5, math.nextafter(1.0, 0.0)),  # strictly below
            (1e308, 1e-308, 1.0),  # extreme normal product
            (1e-300, 1e-20, u),  # subnormal boundary
        ]
        for norm_val, tol, piv in cases:
            if piv > norm_val:
                continue
            A = [[norm_val, 0.0], [0.0, piv]]
            exact_le = Fraction(piv) <= Fraction(tol) * Fraction(norm_val)
            if exact_le:
                with self.assertRaises(SingularMatrixError):
                    lu_factor(A, singular_tol=tol)
            else:
                fac = lu_factor(A, singular_tol=tol)
                self.assertEqual(fac.min_abs_pivot, piv)


class TestNUD031DtypesAndErrstate(unittest.TestCase):
    def test_unsupported_dtypes_rejected(self) -> None:
        bad_arrays = [
            np.array([[1]], dtype="timedelta64[D]"),
            np.array([[1]], dtype="datetime64[D]"),
            np.array([[True]]),
            np.array([[1.0 + 0.0j]]),
            np.array([[(1, 2.0)]], dtype=[("a", "i4"), ("b", "f8")]),
            np.array([[1.0]], dtype=object),
            np.array([["1.0"]]),
        ]
        for arr in bad_arrays:
            with self.assertRaises(TypeError, msg=f"Failed to reject dtype {arr.dtype!r}"):
                lu_factor(arr)

        # Nested timedelta scalar inside list
        with self.assertRaises(TypeError):
            lu_factor([[np.timedelta64(1, "D")]])

        # Valid signed, unsigned, and floating dtypes accepted
        for dt in (
            np.int8,
            np.int32,
            np.int64,
            np.uint8,
            np.uint32,
            np.float16,
            np.float32,
            np.float64,
        ):
            fac = lu_factor(np.array([[2, 1], [1, 3]], dtype=dt))
            self.assertEqual(fac.U.dtype, np.float64)

    def test_numpy_errstate_all_raise_preserved(self) -> None:
        old = np.seterr(all="raise")
        try:
            # Supervisor reproduction
            val = BarycentricInterpolator([-1e308, 1e308], [-1.0, 1.0])(0.0)
            self.assertEqual(val, 0.0)

            # Extreme LU, triangular, residual, backward error under all="raise"
            fac = lu_factor([[1e300, 0.0], [0.0, 1e-300]])
            res = lu_solve(fac, [1e300, 1e-300], A=[[1e300, 0.0], [0.0, 1e-300]])
            np.testing.assert_array_equal(res.solution, np.array([1.0, 1.0]))

            # Failure path must also raise documented exception and preserve errstate
            with self.assertRaises(NumerionNumericalError):
                lu_factor([[1e300, 0.0], [1e-300, 1e-300]])
            with self.assertRaises(NumerionNumericalError):
                residual([[1e308]], [1e10], [0.0])

            self.assertEqual(
                np.geterr(),
                {"divide": "raise", "over": "raise", "under": "raise", "invalid": "raise"},
            )
        finally:
            np.seterr(**old)

    def test_residual_and_backward_error_extreme_subnormal_cases(self) -> None:
        # Both numerator and denominator extremely small
        A = np.array([[1e-200, 0.0], [0.0, 1e-200]])
        x = np.array([1e-100, 1e-100])
        b = np.array([2e-300, 1e-300])
        r = residual(A, x, b)
        self.assertTrue(bool(np.all(np.isfinite(r))))
        nbe = normalized_backward_error(A, x, b)
        assert isinstance(nbe, float)
        self.assertTrue(math.isfinite(nbe))
        self.assertGreater(nbe, 0.0)

        # Vector vs matrix RHS consistency
        B2 = np.column_stack([b, 2.0 * b])
        X2 = np.column_stack([x, 2.0 * x])
        nbe_2d = normalized_backward_error(A, X2, B2)
        assert isinstance(nbe_2d, np.ndarray)
        self.assertAlmostEqual(float(nbe_2d[0]), nbe, places=14)


if __name__ == "__main__":
    unittest.main()
