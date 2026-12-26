"""Differential verification tests for NUMERION M02 against NumPy, SciPy, mpmath, and Fraction."""

from __future__ import annotations

import unittest
from fractions import Fraction

import numpy as np

from numerion import BarycentricInterpolator, gaussian_solve, lu_factor

try:
    import scipy.interpolate
    import scipy.linalg

    HAS_SCIPY = True
except ImportError:  # pragma: no cover
    HAS_SCIPY = False

try:
    import mpmath

    HAS_MPMATH = True
except ImportError:  # pragma: no cover
    HAS_MPMATH = False


class TestDifferentialM02(unittest.TestCase):
    def test_gaussian_solve_vs_numpy_linalg_solve(self) -> None:
        rng = np.random.default_rng(20260415)
        for n in (2, 5, 15, 40):
            A = rng.standard_normal((n, n))
            b = rng.standard_normal(n)
            B = rng.standard_normal((n, 3))

            res1 = gaussian_solve(A, b)
            ref1 = np.linalg.solve(A, b)
            np.testing.assert_allclose(res1.solution, ref1, rtol=1e-12, atol=1e-12)

            res2 = gaussian_solve(A, B)
            ref2 = np.linalg.solve(A, B)
            np.testing.assert_allclose(res2.solution, ref2, rtol=1e-12, atol=1e-12)

    def test_exact_rational_oracle_linear_system(self) -> None:
        # 4x4 Hilbert matrix solved exactly in Fraction arithmetic
        n = 4
        A_frac = [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
        x_exact = [Fraction(1, 1), Fraction(-2, 1), Fraction(3, 1), Fraction(-1, 1)]
        b_frac = [sum(A_frac[i][j] * x_exact[j] for j in range(n)) for i in range(n)]

        A = np.array([[float(v) for v in row] for row in A_frac], dtype=np.float64)
        b = np.array([float(v) for v in b_frac], dtype=np.float64)
        res = gaussian_solve(A, b)
        np.testing.assert_allclose(
            res.solution, [float(v) for v in x_exact], rtol=1e-11, atol=1e-11
        )

    @unittest.skipUnless(HAS_SCIPY, "scipy not installed")
    def test_lu_factor_vs_scipy_linalg_lu_convention(self) -> None:
        # SciPy uses A = P_scipy @ L @ U; NUMERION uses P @ A = L @ U (A[pivots] = L @ U)
        rng = np.random.default_rng(20260416)
        A = rng.standard_normal((8, 8))
        fac = lu_factor(A)
        P_scipy, L_scipy, U_scipy = scipy.linalg.lu(A)

        # Both must reconstruct A accurately
        P_num = np.eye(8)[fac.pivots]
        np.testing.assert_allclose(P_num @ A, fac.L @ fac.U, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(P_scipy.T @ A, L_scipy @ U_scipy, rtol=1e-13, atol=1e-13)
        # Since partial pivoting on generic random matrix has unique max pivots, factors match
        np.testing.assert_allclose(P_num, P_scipy.T, atol=1e-15)
        np.testing.assert_allclose(fac.L, L_scipy, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(fac.U, U_scipy, rtol=1e-13, atol=1e-13)

    @unittest.skipUnless(HAS_SCIPY, "scipy not installed")
    def test_barycentric_vs_scipy_barycentric_interpolator(self) -> None:
        k = np.arange(25)
        nodes = np.cos((2 * k + 1) * np.pi / 50)
        values = np.exp(nodes) * np.cos(3.0 * nodes)
        num_interp = BarycentricInterpolator(nodes, values)
        sci_interp = scipy.interpolate.BarycentricInterpolator(nodes, values)

        qs = np.linspace(-0.98, 0.98, 60)
        np.testing.assert_allclose(num_interp(qs), sci_interp(qs), rtol=1e-13, atol=1e-13)

    @unittest.skipUnless(HAS_MPMATH, "mpmath not installed")
    def test_hilbert_high_precision_mpmath_comparison(self) -> None:
        mpmath.mp.dps = 50
        n = 7
        H_mp = mpmath.matrix([[mpmath.mpf(1) / (i + j + 1) for j in range(n)] for i in range(n)])
        b_mp = mpmath.matrix([mpmath.mpf(1) for _ in range(n)])
        x_mp = mpmath.lu_solve(H_mp, b_mp)
        x_ref = np.array([float(x_mp[i]) for i in range(n)], dtype=np.float64)

        H_np = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)], dtype=np.float64)
        b_np = np.ones(n, dtype=np.float64)
        res = gaussian_solve(H_np, b_np)
        # Hilbert(7) has kappa_inf ~ 9.85e8 -> float64 error ~ 1e-7 relative
        rel_err = float(np.max(np.abs(res.solution - x_ref)) / np.max(np.abs(x_ref)))
        self.assertLess(rel_err, 1e-6)
        assert isinstance(res.normalized_backward_error, float)
        self.assertLess(res.normalized_backward_error, 1e-15)


if __name__ == "__main__":
    unittest.main()
