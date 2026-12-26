"""Regression tests for NUMERION M02 adversarial edge cases and contracts."""

from __future__ import annotations

import math
import unittest

import numpy as np

from numerion import (
    BarycentricInterpolator,
    NumerionNumericalError,
    NumerionValidationError,
    gaussian_solve,
    lu_factor,
    lu_solve,
    normalized_backward_error,
)


class TestRegressionM02(unittest.TestCase):
    def test_small_pivot_without_pivoting_catastrophe_avoided(self) -> None:
        # Classic 2x2 partial pivoting case: eps * x1 + x2 = 1, x1 + x2 = 2
        eps = 1e-16
        A = np.array([[eps, 1.0], [1.0, 1.0]])
        b = np.array([1.0, 2.0])
        res = gaussian_solve(A, b)
        self.assertEqual(res.swap_count, 1)
        np.testing.assert_allclose(res.solution, [1.0, 1.0], rtol=1e-14)
        assert isinstance(res.normalized_backward_error, float)
        self.assertLess(res.normalized_backward_error, 1e-15)

    def test_extreme_scale_backward_error_no_overflow(self) -> None:
        A = np.array([[1e308, 0.0], [0.0, 1e-308]])
        x = np.array([1e-308, 1e308])
        b = np.array([2.0, 2.0])
        eta = normalized_backward_error(A, x, b)
        self.assertTrue(math.isfinite(float(eta)))
        self.assertEqual(eta, 0.0)

    def test_extreme_scale_lu_underflow_raises_instead_of_silent_corruption(self) -> None:
        A = np.array([[1e300, 1e300], [1e-300, 2e-300]])
        with self.assertRaises(NumerionNumericalError):
            lu_factor(A)

    def test_barycentric_signed_zero_duplicate_rejected(self) -> None:
        with self.assertRaises(NumerionValidationError):
            BarycentricInterpolator([-0.0, +0.0], [1.0, 2.0])

    def test_barycentric_extreme_domain_weights_remain_finite(self) -> None:
        nodes = np.array([-1e300, 0.0, 1e300])
        values = np.array([1.0, 2.0, 3.0])
        interp = BarycentricInterpolator(nodes, values)
        self.assertTrue(bool(np.all(np.isfinite(interp.weights))))
        self.assertAlmostEqual(float(interp(0.0)), 2.0, places=15)
        self.assertAlmostEqual(float(interp(5e299)), 2.5, places=14)

    def test_lu_reuse_matches_fresh_gaussian_solve_bitwise(self) -> None:
        rng = np.random.default_rng(20260410)
        A = rng.standard_normal((12, 12))
        B = rng.standard_normal((12, 4))
        fac = lu_factor(A)
        res_reuse = lu_solve(fac, B, A=A)
        res_direct = gaussian_solve(A, B)
        np.testing.assert_array_equal(res_reuse.solution, res_direct.solution)
        assert res_reuse.residual is not None and res_direct.residual is not None
        np.testing.assert_array_equal(res_reuse.residual, res_direct.residual)


if __name__ == "__main__":
    unittest.main()
