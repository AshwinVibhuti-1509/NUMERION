"""Unit tests for numerion.linalg (partial-pivoting LU and triangular solvers)."""

from __future__ import annotations

import unittest

import numpy as np

from numerion import (
    LinearSolveResult,
    LUFactorization,
    NumerionNumericalError,
    NumerionValidationError,
    SingularMatrixError,
    backward_substitute,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
)


class TestLinearAlgebra(unittest.TestCase):
    def test_lu_factor_pa_equals_lu_and_late_l_swap(self) -> None:
        # Constructed so row swaps happen at step 0 AND step 1 (verifying L[k,:k] swap)
        A = np.array(
            [
                [0.0, 1.0, 2.0, 3.0],
                [2.0, 1.0, 0.0, 1.0],
                [1.0, 0.5, 5.0, 2.0],
                [0.5, 4.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        fac = lu_factor(A)
        self.assertIsInstance(fac, LUFactorization)
        self.assertGreaterEqual(fac.swap_count, 2)
        np.testing.assert_allclose(A[fac.pivots, :], fac.L @ fac.U, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(np.diag(fac.L), np.ones(4))
        np.testing.assert_array_equal(np.triu(fac.L, k=1), np.zeros((4, 4)))
        np.testing.assert_array_equal(np.tril(fac.U, k=-1), np.zeros((4, 4)))
        # Multipliers bounded by 1 under partial pivoting
        self.assertLessEqual(float(np.max(np.abs(fac.L))), 1.0 + 1e-15)
        # Immutability
        self.assertFalse(fac.L.flags.writeable)
        self.assertFalse(fac.U.flags.writeable)
        self.assertFalse(fac.pivots.flags.writeable)

    def test_deterministic_tie_breaking_first_max(self) -> None:
        # Column 0 has ties |2.0| in rows 0, 1, 2 -> first max (row 0) must be chosen (0 swaps)
        A = np.array([[2.0, 1.0, 0.0], [-2.0, 3.0, 1.0], [2.0, 0.0, 4.0]])
        fac = lu_factor(A)
        self.assertEqual(int(fac.pivots[0]), 0)

    def test_singular_tol_zero_accepts_tiny_scaled_identity(self) -> None:
        A = 1e-100 * np.eye(3)
        b = np.array([1e-100, -2e-100, 3e-100])
        res = gaussian_solve(A, b, singular_tol=0.0)
        np.testing.assert_allclose(res.solution, [1.0, -2.0, 3.0], rtol=1e-14)
        self.assertFalse(lu_factor(A).near_singular)

    def test_singular_matrix_raises_singular_matrix_error(self) -> None:
        A_zero = np.zeros((3, 3))
        with self.assertRaises(SingularMatrixError):
            lu_factor(A_zero)

        A_rank_def = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]])
        with self.assertRaises(SingularMatrixError):
            lu_factor(A_rank_def)

        # Positive singular_tol rejects near-singular pivot
        A_near = np.array([[1.0, 1.0], [1.0, 1.0 + 1e-12]])
        with self.assertRaises(SingularMatrixError):
            lu_factor(A_near, singular_tol=1e-10)

    def test_near_singular_heuristic_is_scale_aware(self) -> None:
        A_ill = np.array([[1.0, 1.0], [1.0, 1.0 + 4.440892098500626e-16]])
        # Scale by 1e50 and 1e-50: near_singular should remain True
        self.assertTrue(lu_factor(A_ill * 1e50).near_singular)
        self.assertTrue(lu_factor(A_ill * 1e-50).near_singular)
        # Well-conditioned tiny matrix is NOT near_singular
        self.assertFalse(lu_factor(1e-200 * np.eye(4)).near_singular)

    def test_extreme_scale_multiplier_underflow_guard(self) -> None:
        A = np.array([[1e300, 1e300], [1e-300, 2e-300]], dtype=np.float64)
        with self.assertRaises(NumerionNumericalError):
            lu_factor(A)

    def test_forward_and_backward_substitute_1d_and_2d(self) -> None:
        L = np.array([[2.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 2.0, 4.0]])
        y_true = np.array([1.0, -2.0, 3.0])
        b1 = L @ y_true
        np.testing.assert_allclose(forward_substitute(L, b1), y_true, rtol=1e-14)

        Y_true = np.array([[1.0, 2.0], [-2.0, 0.5], [3.0, -1.0]])
        B2 = L @ Y_true
        np.testing.assert_allclose(forward_substitute(L, B2), Y_true, rtol=1e-14)

        # Unit diagonal ignores diagonal values
        L_unit = np.array([[99.0, 0.0], [2.0, -5.0]])
        np.testing.assert_allclose(
            forward_substitute(L_unit, [3.0, 7.0], unit_diagonal=True), [3.0, 1.0]
        )

        # Non-triangular rejected
        with self.assertRaises(NumerionValidationError):
            forward_substitute([[1.0, 0.5], [0.0, 1.0]], [1.0, 2.0])
        with self.assertRaises(NumerionValidationError):
            backward_substitute([[1.0, 0.0], [0.5, 1.0]], [1.0, 2.0])

        # Zero diagonal raises SingularMatrixError
        with self.assertRaises(SingularMatrixError):
            forward_substitute([[1.0, 0.0], [2.0, 0.0]], [1.0, 2.0])
        with self.assertRaises(SingularMatrixError):
            backward_substitute([[1.0, 2.0], [0.0, 0.0]], [1.0, 2.0])

    def test_lu_solve_with_and_without_A_and_2d_rhs(self) -> None:
        A = np.array([[3.0, 2.0, -1.0], [2.0, -2.0, 4.0], [-1.0, 0.5, -1.0]])
        B = np.array([[1.0, 2.0], [-2.0, 0.0], [0.0, -1.0]])
        fac = lu_factor(A)

        res_no_a = lu_solve(fac, B)
        self.assertIsInstance(res_no_a, LinearSolveResult)
        self.assertIsNone(res_no_a.residual)
        self.assertIsNone(res_no_a.residual_inf_norm)
        self.assertIsNone(res_no_a.normalized_backward_error)
        self.assertEqual(res_no_a.solution.shape, (3, 2))
        np.testing.assert_allclose(A @ res_no_a.solution, B, rtol=1e-13, atol=1e-13)

        res_with_a = lu_solve(fac, B, A=A)
        assert res_with_a.residual is not None
        assert isinstance(res_with_a.residual_inf_norm, np.ndarray)
        assert isinstance(res_with_a.normalized_backward_error, np.ndarray)
        self.assertEqual(res_with_a.residual.shape, (3, 2))
        self.assertEqual(res_with_a.residual_inf_norm.shape, (2,))
        self.assertEqual(res_with_a.normalized_backward_error.shape, (2,))
        self.assertTrue(bool(np.all(res_with_a.normalized_backward_error < 1e-14)))

    def test_tampered_lu_factorization_validation(self) -> None:
        A = np.eye(3)
        fac = lu_factor(A)

        # Invalid pivot permutation (duplicate index)
        bad_piv = LUFactorization(
            pivots=np.array([0, 0, 2], dtype=np.int64),
            L=fac.L,
            U=fac.U,
            swap_count=0,
            matrix_inf_norm=1.0,
            min_abs_pivot=1.0,
            near_singular=False,
        )
        with self.assertRaises(NumerionValidationError):
            lu_solve(bad_piv, [1.0, 2.0, 3.0])

        # Non-unit diagonal in L
        bad_L = LUFactorization(
            pivots=fac.pivots,
            L=2.0 * np.eye(3),
            U=fac.U,
            swap_count=0,
            matrix_inf_norm=1.0,
            min_abs_pivot=1.0,
            near_singular=False,
        )
        with self.assertRaises(NumerionValidationError):
            lu_solve(bad_L, [1.0, 2.0, 3.0])

        # Singular U in manually constructed factorization
        bad_U = LUFactorization(
            pivots=fac.pivots,
            L=fac.L,
            U=np.diag([1.0, 0.0, 1.0]),
            swap_count=0,
            matrix_inf_norm=1.0,
            min_abs_pivot=0.0,
            near_singular=True,
        )
        with self.assertRaises(SingularMatrixError):
            lu_solve(bad_U, [1.0, 2.0, 3.0])


if __name__ == "__main__":
    unittest.main()
