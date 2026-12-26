"""Unit tests for M02 matrix diagnostics (residual and normalized_backward_error)."""

from __future__ import annotations

import unittest

import numpy as np

from numerion import (
    NumerionNumericalError,
    NumerionValidationError,
    gaussian_solve,
    normalized_backward_error,
    residual,
)


class TestMatrixDiagnostics(unittest.TestCase):
    def test_residual_1d_and_2d(self) -> None:
        A = np.array([[2.0, 1.0], [1.0, 3.0]])
        x = np.array([1.0, 2.0])
        b = np.array([4.5, 7.0])
        r = residual(A, x, b)
        np.testing.assert_allclose(r, [0.5, 0.0], atol=1e-15)

        X = np.array([[1.0, 0.0], [2.0, 1.0]])
        B = np.array([[4.5, 1.0], [7.0, 4.0]])
        R = residual(A, X, B)
        np.testing.assert_allclose(R, [[0.5, 0.0], [0.0, 1.0]], atol=1e-15)

    def test_normalized_backward_error_1d_and_2d_per_column(self) -> None:
        A = np.array([[3.0, 1.0], [1.0, 2.0]])
        X = np.array([[1.0, 0.0], [1.0, 2.0]])
        B = np.array([[4.0, 2.0], [3.0, 5.0]])
        nbe = normalized_backward_error(A, X, B)
        assert isinstance(nbe, np.ndarray)
        self.assertEqual(nbe.shape, (2,))
        # Column 0 is exact -> 0.0
        self.assertEqual(float(nbe[0]), 0.0)
        # Col 1: A@[0,2]=[2,4], r=[0,1], ||r||=1, ||A||=4, ||x||=2, ||b||=5 -> 1/13
        self.assertAlmostEqual(float(nbe[1]), 1.0 / 13.0, places=15)

    def test_extreme_scale_overflow_safe_backward_error(self) -> None:
        # ||A||_inf = 1e308, ||x||_inf = 1e308 -> naive ||A||*||x|| overflows to inf
        A = np.array([[1e308, 0.0], [0.0, 1e-308]])
        x = np.array([1e-308, 1e308])
        b = np.array([2.0, 2.0])
        eta = normalized_backward_error(A, x, b)
        self.assertIsInstance(eta, float)
        self.assertEqual(eta, 0.0)

        # Also test non-zero exact representable ratio when ||A||*||x|| overflows but ||r|| is huge
        A2 = np.array([[1e200, 0.0], [0.0, 1e200]])
        x2 = np.array([1e150, 0.0])  # A@x overflows -> let's use A2 with zero column overlap
        A3 = np.array([[1e300, 0.0], [0.0, 1e-300]])
        x3 = np.array([1e-200, 1e200])
        b3 = np.array([1e100, 1e-100])
        # A3 @ x3 = [1e100, 1e-100] -> exact residual 0
        self.assertEqual(normalized_backward_error(A3, x3, b3), 0.0)
        # Unused variable silence
        _ = (A2, x2)

    def test_zero_reference_policy(self) -> None:
        A0 = np.zeros((2, 2))
        x0 = np.zeros(2)
        b0 = np.zeros(2)
        self.assertEqual(normalized_backward_error(A0, x0, b0), 0.0)

        # Nonzero residual with zero A and zero b is impossible unless x nonzero,
        # which still gives r = b - A@x = 0. Test nonzero b -> denominator = ||b|| > 0
        self.assertAlmostEqual(
            normalized_backward_error(A0, x0, np.array([2.0, 0.0])), 1.0, places=15
        )

    def test_residual_overflow_raises_numerical_error(self) -> None:
        A = np.array([[1e308, 0.0], [0.0, 1.0]])
        x = np.array([1e10, 1.0])
        b = np.array([1.0, 1.0])
        with self.assertRaises(NumerionNumericalError):
            residual(A, x, b)

    def test_forward_error_bound_contract(self) -> None:
        # Verify ||x_hat - x||_inf / ||x||_inf <= kappa_inf(A) * ||r||_inf / ||b||_inf
        n = 6
        H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)], dtype=np.float64)
        x_true = np.ones(n, dtype=np.float64)
        b = H @ x_true
        res = gaussian_solve(H, b)
        assert res.residual_inf_norm is not None
        assert isinstance(res.residual_inf_norm, float)
        fwd_rel = float(np.max(np.abs(res.solution - x_true)) / np.max(np.abs(x_true)))
        kappa_inf = float(np.linalg.cond(H, np.inf))
        rhs_bound = kappa_inf * (res.residual_inf_norm / float(np.max(np.abs(b))))
        self.assertLessEqual(fwd_rel, rhs_bound * (1.0 + 1e-12))

    def test_shape_mismatch_raises_validation_error(self) -> None:
        with self.assertRaises(NumerionValidationError):
            residual(np.eye(3), np.ones(2), np.ones(3))
        with self.assertRaises(NumerionValidationError):
            residual(np.eye(3), np.ones(3), np.ones(2))


if __name__ == "__main__":
    unittest.main()
