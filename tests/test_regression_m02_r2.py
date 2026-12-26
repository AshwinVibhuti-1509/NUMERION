"""Regression tests for NUMERION-M02-R2 (NU-D034, NU-D035, NU-D036)."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

import numpy as np

from numerion import (
    BarycentricInterpolator,
    NumerionNumericalError,
    backward_substitute,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
)

_U = math.ulp(0.0)


def _exact_solve_2x2(A: list[list[float]], b: list[float]) -> list[Fraction]:
    """Exact 2x2 rational reference solver using fractions.Fraction."""
    a00, a01 = Fraction(A[0][0]), Fraction(A[0][1])
    a10, a11 = Fraction(A[1][0]), Fraction(A[1][1])
    b0, b1 = Fraction(b[0]), Fraction(b[1])
    det = a00 * a11 - a01 * a10
    assert det != 0
    return [(a11 * b0 - a01 * b1) / det, (-a10 * b0 + a00 * b1) / det]


class TestNUD034SubnormalSchurProducts(unittest.TestCase):
    """NU-D034: Detect consequential inexact nonzero subnormal Schur products."""

    def test_supervisor_counterexample_a_rejected(self) -> None:
        A = [[1.0, 3.0 * _U], [0.5, 3.0 * _U]]
        b = [0.0, 3.0 * _U]
        exact = _exact_solve_2x2(A, b)
        self.assertEqual(exact, [Fraction(-6) * Fraction(_U), Fraction(2)])
        with self.assertRaises(NumerionNumericalError):
            lu_factor(A)
        with self.assertRaises(NumerionNumericalError):
            gaussian_solve(A, b)

    def test_supervisor_counterexample_b_rejected_as_numerical_not_singular(self) -> None:
        A = [[1.0, 3.0 * _U], [0.5, 2.0 * _U]]
        b = [0.0, _U]
        exact = _exact_solve_2x2(A, b)
        self.assertEqual(exact, [Fraction(-6) * Fraction(_U), Fraction(2)])
        with self.assertRaises(NumerionNumericalError) as ctx:
            gaussian_solve(A, b)
        # Must NOT be misclassified as SingularMatrixError
        self.assertIs(type(ctx.exception), NumerionNumericalError)

    def test_exact_representable_subnormal_schur_products_preserved(self) -> None:
        # 0.5 * (2*u) = u is exact; trailing pivot 3*u - u = 2*u is exact
        A = [[1.0, 2.0 * _U], [0.5, 3.0 * _U]]
        b = [0.0, 2.0 * _U]
        exact = _exact_solve_2x2(A, b)
        res = gaussian_solve(A, b)
        self.assertEqual(res.solution.tolist(), [float(exact[0]), float(exact[1])])

        # Exact power-of-two subnormal uniform scaling
        scale = 2.0**-1040
        A_sub = [[2.0 * scale, scale], [scale, 3.0 * scale]]
        b_sub = [3.0 * scale, 4.0 * scale]
        res_sub = gaussian_solve(A_sub, b_sub)
        np.testing.assert_allclose(res_sub.solution, np.array([1.0, 1.0]), rtol=1e-15)

    def test_inexact_nonzero_subnormal_products_and_1e_315_rejected(self) -> None:
        for A in (
            [[1.0, 5.0 * _U], [0.5, 5.0 * _U]],
            [[1.0, 3.0 * _U], [0.25, 3.0 * _U]],
            [[2.0 * 1e-315, 1e-315], [1e-315, 3.0 * 1e-315]],
        ):
            with self.assertRaises(NumerionNumericalError):
                lu_factor(A)

    def test_products_rounding_to_zero_rejected(self) -> None:
        for A in (
            [[1.0, _U], [0.5, _U]],
            [[1.0, 1e-300], [1e-300, 0.0]],
        ):
            with self.assertRaises(NumerionNumericalError):
                lu_factor(A)

    def test_negative_operands_and_pivoted_systems(self) -> None:
        # Negative operands producing inexact -1.5*u
        with self.assertRaises(NumerionNumericalError):
            lu_factor([[-1.0, 3.0 * _U], [0.5, -3.0 * _U]])
        # Pivoted system: row 1 swaps to row 0, then m = 0.5, p = 3*u -> inexact 1.5*u
        with self.assertRaises(NumerionNumericalError):
            lu_factor([[0.5, 3.0 * _U], [1.0, 3.0 * _U]])
        # Pivoted exact representable subnormal product succeeds
        A_piv = [[0.5, 3.0 * _U], [1.0, 2.0 * _U]]
        b_piv = [2.0 * _U, 0.0]
        exact = _exact_solve_2x2(A_piv, b_piv)
        res = gaussian_solve(A_piv, b_piv)
        self.assertEqual(res.solution.tolist(), [float(exact[0]), float(exact[1])])

    def test_vector_and_matrix_rhs_and_ordinary_reconstruction(self) -> None:
        A = np.array([[2.0, 1.0, -1.0], [-3.0, -1.0, 2.0], [-2.0, 1.0, 2.0]])
        fac = lu_factor(A)
        np.testing.assert_allclose(A[fac.pivots, :], fac.L @ fac.U, atol=1e-14)
        b_vec = np.array([8.0, -11.0, -3.0])
        B_mat = np.column_stack([b_vec, 2.0 * b_vec])
        r1 = lu_solve(fac, b_vec, A=A)
        r2 = lu_solve(fac, B_mat, A=A)
        np.testing.assert_allclose(r1.solution, np.array([2.0, 3.0, -1.0]), atol=1e-13)
        np.testing.assert_allclose(r2.solution[:, 0], r1.solution, atol=1e-14)
        np.testing.assert_allclose(r2.solution[:, 1], 2.0 * r1.solution, atol=1e-13)

    def test_existing_mixed_scale_multiplier_rejection_preserved(self) -> None:
        for A in ([[1e300, 0.0], [1e-300, 1e-300]], [[1e308, 0.0], [1e-15, 1e-15]]):
            with self.assertRaises(NumerionNumericalError):
                lu_factor(A)


class TestNUD035TriangularIntermediateLoss(unittest.TestCase):
    """NU-D035: Guard stored binary64 intermediates across recurrences and stages."""

    def test_supervisor_counterexample_a_and_b_rejected(self) -> None:
        A = [[1.0, 0.0], [0.5, _U]]
        # Counterexample A: exact y1 = 0.5*u -> 0.0, exact x = [u, 0.5]
        exact_a = _exact_solve_2x2(A, [_U, _U])
        self.assertEqual(exact_a, [Fraction(_U), Fraction(1, 2)])
        with self.assertRaises(NumerionNumericalError):
            gaussian_solve(A, [_U, _U])

        # Counterexample B: exact y1 = 1.5*u -> 2*u, exact x = [u, 1.5]
        exact_b = _exact_solve_2x2(A, [_U, 2.0 * _U])
        self.assertEqual(exact_b, [Fraction(_U), Fraction(3, 2)])
        with self.assertRaises(NumerionNumericalError):
            gaussian_solve(A, [_U, 2.0 * _U])

    def test_supervisor_counterexample_c_rejected(self) -> None:
        U = [[1.0, 1e308], [0.0, 2.0]]
        b = [0.0, _U]
        with self.assertRaises(NumerionNumericalError):
            backward_substitute(U, b)

    def test_subsequent_recurrence_amplification_inexact_subnormal_rejected(self) -> None:
        # x1 = 1.5*u -> rounds to 2*u, then amplified by 1e308 in row 0
        U = [[1.0, 1e308], [0.0, 2.0]]
        with self.assertRaises(NumerionNumericalError):
            backward_substitute(U, [0.0, 3.0 * _U])
        # Forward recurrence amplification: y0 = 0.5*u -> 0.0, used in row 1
        L = [[2.0, 0.0], [1e308, 1.0]]
        with self.assertRaises(NumerionNumericalError):
            forward_substitute(L, [_U, 0.0])

    def test_reusable_lu_factor_and_multiple_rhs(self) -> None:
        A = np.array([[1.0, 0.0], [0.5, _U]], dtype=np.float64)
        fac = lu_factor(A)
        # Exact subnormal intermediate (y = [2*u, u]) succeeds cleanly
        r_ok = lu_solve(fac, [2.0 * _U, 2.0 * _U], A=A)
        self.assertEqual(r_ok.solution.tolist(), [2.0 * _U, 1.0])
        # Multi-RHS where col 0 is exact and col 1 suffers forward-stage loss raises
        B_mixed = np.array([[2.0 * _U, _U], [2.0 * _U, _U]], dtype=np.float64)
        with self.assertRaises(NumerionNumericalError):
            lu_solve(fac, B_mixed, A=A)
        # Multi-RHS where all columns have exact intermediates succeeds
        B_ok = np.array([[2.0 * _U, 4.0 * _U], [2.0 * _U, 4.0 * _U]], dtype=np.float64)
        r_multi = lu_solve(fac, B_ok, A=A)
        np.testing.assert_array_equal(
            r_multi.solution, np.array([[2.0 * _U, 4.0 * _U], [1.0, 2.0]])
        )

    def test_legitimate_subnormal_outputs_and_nu_d027_preserved(self) -> None:
        # Exact representable subnormal intermediate feeding 1e308 succeeds
        U_exact = [[1.0, 1e308], [0.0, 2.0]]
        x_exact = backward_substitute(U_exact, [0.0, 2.0 * _U])
        self.assertEqual(x_exact[1], _U)
        self.assertAlmostEqual(float(x_exact[0]), -1e308 * _U, places=30)

        # Standalone diagonal final-result rounding with no downstream recurrence
        x_diag = backward_substitute([[1.0, 0.0], [0.0, 2.0]], [1.0, _U])
        self.assertEqual(x_diag.tolist(), [1.0, 0.0])

        # Original NU-D027 counterexamples preserved
        self.assertEqual(
            backward_substitute([[_U, _U], [0.0, 1.0]], [0.0, 0.5]).tolist(),
            [-0.5, 0.5],
        )
        self.assertEqual(
            forward_substitute([[1.0, 0.0], [_U, _U]], [0.5, 0.0]).tolist(),
            [0.5, -0.5],
        )

    def test_caller_non_mutation_and_errstate_preservation(self) -> None:
        A = np.array([[1.0, 0.0], [0.5, _U]], dtype=np.float64)
        b_bad = np.array([_U, _U], dtype=np.float64)
        b_good = np.array([2.0 * _U, 2.0 * _U], dtype=np.float64)
        A_copy = A.copy()
        b_bad_copy = b_bad.copy()
        b_good_copy = b_good.copy()

        old_err = np.seterr(all="raise")
        try:
            with self.assertRaises(NumerionNumericalError):
                gaussian_solve(A, b_bad)
            res = gaussian_solve(A, b_good)
            self.assertEqual(res.solution.tolist(), [2.0 * _U, 1.0])
            self.assertEqual(
                np.geterr(),
                {"divide": "raise", "over": "raise", "under": "raise", "invalid": "raise"},
            )
        finally:
            np.seterr(**old_err)

        np.testing.assert_array_equal(A, A_copy)
        np.testing.assert_array_equal(b_bad, b_bad_copy)
        np.testing.assert_array_equal(b_good, b_good_copy)


class TestNUD036InterpolationRoundingContract(unittest.TestCase):
    """NU-D036: Verify documented scalar/batch tolerance and exact node hits."""

    def test_ordinary_scalar_batch_within_tolerance_and_exact_nodes(self) -> None:
        nodes = np.linspace(-1.0, 1.0, 3)
        values = np.exp(nodes)
        p = BarycentricInterpolator(nodes, values)
        queries = np.linspace(-0.91, 0.91, 23)
        batch_vals = p(queries)
        scalar_vals = np.array([p(float(q)) for q in queries])
        np.testing.assert_allclose(batch_vals, scalar_vals, rtol=1e-14, atol=1e-15)
        # Exact node hits remain bit-for-bit identical
        np.testing.assert_array_equal(p(nodes), values)
        for xi, yi in zip(nodes, values, strict=True):
            self.assertEqual(p(float(xi)), float(yi))


if __name__ == "__main__":
    unittest.main()
