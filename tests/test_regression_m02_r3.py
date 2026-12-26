"""Regression tests for NUMERION-M02-R3 localized boundary guard fixes (NU-D037, NU-D038)."""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

import numpy as np

from numerion.exceptions import NumerionNumericalError
from numerion.linalg import (
    backward_substitute,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
)

_U = math.ulp(0.0)
_P = sys.float_info.min
_M = math.nextafter(1.0, 0.0)
_B2 = math.nextafter(2.0 * _P, 0.0)


def _exact_solve_2x2(
    a00: float,
    a01: float,
    a10: float,
    a11: float,
    b0: float,
    b1: float,
) -> tuple[Fraction, Fraction]:
    """Compute exact rational solution to a 2x2 system using actual binary64 inputs."""
    f00, f01 = Fraction(a00), Fraction(a01)
    f10, f11 = Fraction(a10), Fraction(a11)
    fb0, fb1 = Fraction(b0), Fraction(b1)
    det = f00 * f11 - f01 * f10
    assert det != 0
    x0 = (fb0 * f11 - f01 * fb1) / det
    x1 = (f00 * fb1 - fb0 * f10) / det
    return x0, x1


class TestNUD037NormalSubnormalBoundary(unittest.TestCase):
    """NU-D037: Normal/subnormal boundary rounding (<= DBL_MIN) in Schur and triangular guards."""

    def test_schur_counterexample_a_exact_reference_and_rejection(self) -> None:
        A = [[1.0, _P], [_M, _P + _U]]
        b = [0.0, 3.0 * _U]

        # Exact rational reference confirms exact solution is [-2*p, 2].
        x0_exact, x1_exact = _exact_solve_2x2(1.0, _P, _M, _P + _U, 0.0, 3.0 * _U)
        self.assertEqual(x0_exact, Fraction(-2) * Fraction(_P))
        self.assertEqual(x1_exact, Fraction(2))

        with self.assertRaises(NumerionNumericalError):
            gaussian_solve(A, b)
        with self.assertRaises(NumerionNumericalError):
            lu_factor(A)

    def test_schur_counterexample_b_exact_reference_and_not_singular(self) -> None:
        A = [[1.0, _P], [_M, _P]]
        b = [0.0, _U]

        # Matrix is mathematically nonsingular with exact solution [-2*p, 2].
        x0_exact, x1_exact = _exact_solve_2x2(1.0, _P, _M, _P, 0.0, _U)
        self.assertEqual(x0_exact, Fraction(-2) * Fraction(_P))
        self.assertEqual(x1_exact, Fraction(2))

        # Must raise NumerionNumericalError, NOT SingularMatrixError.
        with self.assertRaises(NumerionNumericalError):
            gaussian_solve(A, b)
        with self.assertRaises(NumerionNumericalError):
            lu_factor(A)

    def test_schur_boundary_negative_operands(self) -> None:
        for sign_m in (-1.0, 1.0):
            for sign_p in (-1.0, 1.0):
                A = [[1.0, sign_p * _P], [sign_m * _M, sign_m * sign_p * _P]]
                with self.assertRaises(NumerionNumericalError):
                    lu_factor(A)

    def test_triangular_backward_boundary_exact_reference_and_rejection(self) -> None:
        U = [[_U, 1.0], [0.0, 2.0]]
        b = [_P, _B2]

        # Exact rational reference: x1 = (2p - u)/2 = p - u/2, x0 = (p - x1)/u = 1/2.
        x1_exact = Fraction(_B2) / Fraction(2.0)
        x0_exact = (Fraction(_P) - x1_exact) / Fraction(_U)
        self.assertEqual(x1_exact, Fraction(_P) - Fraction(_U) / 2)
        self.assertEqual(x0_exact, Fraction(1, 2))

        with self.assertRaises(NumerionNumericalError):
            backward_substitute(U, b)

    def test_triangular_forward_boundary_exact_reference_and_rejection(self) -> None:
        L = [[2.0, 0.0], [1.0, _U]]
        b = [_B2, _P]

        # Exact rational reference: y0 = p - u/2, y1 = (p - y0)/u = 1/2.
        y0_exact = Fraction(_B2) / Fraction(2.0)
        y1_exact = (Fraction(_P) - y0_exact) / Fraction(_U)
        self.assertEqual(y0_exact, Fraction(_P) - Fraction(_U) / 2)
        self.assertEqual(y1_exact, Fraction(1, 2))

        with self.assertRaises(NumerionNumericalError):
            forward_substitute(L, b)

    def test_triangular_boundary_negative_operands_and_multi_rhs(self) -> None:
        # Negative operands
        with self.assertRaises(NumerionNumericalError):
            backward_substitute([[_U, -1.0], [0.0, -2.0]], [-_P, _B2])
        with self.assertRaises(NumerionNumericalError):
            forward_substitute([[-2.0, 0.0], [-1.0, _U]], [_B2, -_P])

        # Multi-RHS where column 0 is benign and column 1 triggers boundary rounding
        B_multi_back = np.array([[_P, _P], [2.0 * _P, _B2]], dtype=np.float64)
        with self.assertRaises(NumerionNumericalError):
            backward_substitute([[_U, 1.0], [0.0, 2.0]], B_multi_back)

        B_multi_fwd = np.array([[2.0 * _P, _B2], [_P, _P]], dtype=np.float64)
        with self.assertRaises(NumerionNumericalError):
            forward_substitute([[2.0, 0.0], [1.0, _U]], B_multi_fwd)

    def test_exact_smallest_normal_and_subnormal_products_preserved(self) -> None:
        # 0.5 * (2*p) == p exactly; trailing entry 2*p -> Schur pivot = p exactly.
        A_norm = [[1.0, 2.0 * _P], [0.5, 2.0 * _P]]
        b_norm = [3.0 * _P, 2.5 * _P]
        x0_ex, x1_ex = _exact_solve_2x2(1.0, 2.0 * _P, 0.5, 2.0 * _P, 3.0 * _P, 2.5 * _P)
        res = gaussian_solve(A_norm, b_norm)
        self.assertEqual(res.solution[0], float(x0_ex))
        self.assertEqual(res.solution[1], float(x1_ex))

        # Negative exact smallest-normal product: (-0.5) * (2*p) == -p exactly.
        A_neg = [[1.0, 2.0 * _P], [-0.5, 0.0]]
        b_neg = [3.0 * _P, -0.5 * _P]
        x0_n, x1_n = _exact_solve_2x2(1.0, 2.0 * _P, -0.5, 0.0, 3.0 * _P, -0.5 * _P)
        res_n = lu_solve(lu_factor(A_neg), b_neg, A=A_neg)
        self.assertEqual(res_n.solution[0], float(x0_n))
        self.assertEqual(res_n.solution[1], float(x1_n))

        # Exact subnormal product: 0.5 * (2**-1040) == 2**-1041 exactly.
        s = 2.0**-1040
        A_sub = [[1.0, s], [0.5, 1.5 * s]]
        b_sub = [2.0 * s, 2.0 * s]
        x0_s, x1_s = _exact_solve_2x2(1.0, s, 0.5, 1.5 * s, 2.0 * s, 2.0 * s)
        res_s = gaussian_solve(A_sub, b_sub)
        self.assertEqual(res_s.solution[0], float(x0_s))
        self.assertEqual(res_s.solution[1], float(x1_s))

    def test_exact_smallest_normal_intermediate_quotients_preserved(self) -> None:
        # Backward: (2*p) / 2.0 == p exactly -> x = [0.0, p].
        x_back = backward_substitute([[_U, 1.0], [0.0, 2.0]], [_P, 2.0 * _P])
        self.assertEqual(x_back[0], 0.0)
        self.assertEqual(x_back[1], _P)

        # Forward: (2*p) / 2.0 == p exactly -> y = [p, 0.0].
        y_fwd = forward_substitute([[2.0, 0.0], [1.0, _U]], [2.0 * _P, _P])
        self.assertEqual(y_fwd[0], _P)
        self.assertEqual(y_fwd[1], 0.0)

        # Negative exact smallest-normal intermediate with multiple RHS.
        B_exact = np.array([[_P, -_P], [2.0 * _P, -2.0 * _P]], dtype=np.float64)
        X_exact = backward_substitute([[_U, 1.0], [0.0, 2.0]], B_exact)
        self.assertEqual(X_exact[0, 0], 0.0)
        self.assertEqual(X_exact[1, 0], _P)
        self.assertEqual(X_exact[0, 1], 0.0)
        self.assertEqual(X_exact[1, 1], -_P)


class TestNUD038FastPathZeroQuotientDetection(unittest.TestCase):
    """NU-D038: Fast-path nonzero-numerator zero-quotient underflow detection."""

    def test_backward_fast_path_zero_underflow_exact_reference_and_rejection(self) -> None:
        U = [
            [1.0, 1e140, 0.0],
            [0.0, 1e140, 1e-140],
            [0.0, 0.0, 1.0],
        ]
        b = [0.0, 0.0, 1e-140]

        # Exact rational reference confirms x1 != 0 and x0 ~ 1e-280 is representable.
        x2_ex = Fraction(1e-140)
        x1_ex = -Fraction(1e-140) * x2_ex / Fraction(1e140)
        x0_ex = -Fraction(1e140) * x1_ex
        self.assertNotEqual(x1_ex, 0)
        self.assertAlmostEqual(float(x0_ex), 1e-280, delta=1e-294)

        with self.assertRaises(NumerionNumericalError):
            backward_substitute(U, b)

    def test_forward_fast_path_zero_underflow_exact_reference_and_rejection(self) -> None:
        L = [
            [1.0, 0.0, 0.0],
            [1e-140, 1e140, 0.0],
            [0.0, 1e140, 1.0],
        ]
        b = [1e-140, 0.0, 0.0]

        y0_ex = Fraction(1e-140)
        y1_ex = -Fraction(1e-140) * y0_ex / Fraction(1e140)
        y2_ex = -Fraction(1e140) * y1_ex
        self.assertNotEqual(y1_ex, 0)
        self.assertAlmostEqual(float(y2_ex), 1e-280, delta=1e-294)

        with self.assertRaises(NumerionNumericalError):
            forward_substitute(L, b)

    def test_fast_path_zero_underflow_negative_and_multi_rhs(self) -> None:
        U_neg = [
            [1.0, -1e140, 0.0],
            [0.0, -1e140, 1e-140],
            [0.0, 0.0, 1.0],
        ]
        with self.assertRaises(NumerionNumericalError):
            backward_substitute(U_neg, [0.0, 0.0, -1e-140])

        # Multiple RHS: column 0 is all zeros (benign), column 1 triggers underflow.
        B_back = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 1e-140]], dtype=np.float64)
        with self.assertRaises(NumerionNumericalError):
            backward_substitute(
                [[1.0, 1e140, 0.0], [0.0, 1e140, 1e-140], [0.0, 0.0, 1.0]],
                B_back,
            )

        B_fwd = np.array([[0.0, 1e-140], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
        with self.assertRaises(NumerionNumericalError):
            forward_substitute(
                [[1.0, 0.0, 0.0], [1e-140, 1e140, 0.0], [0.0, 1e140, 1.0]],
                B_fwd,
            )

    def test_legitimate_zero_numerators_and_unconsumed_final_rounding_preserved(self) -> None:
        # Legitimate zero numerator on intermediate row -> exact zero preserved.
        U = [
            [1.0, 1e140, 0.0],
            [0.0, 1e140, 1e-140],
            [0.0, 0.0, 1.0],
        ]
        x_zero = backward_substitute(U, [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(x_zero, np.zeros(3))

        # Exact cancellation to zero numerator on intermediate row -> preserved.
        x_cancel = backward_substitute(
            [[1.0, 1e140, 0.0], [0.0, 1e140, 1.0], [0.0, 0.0, 1.0]],
            [2.0, 1.0, 1.0],
        )
        np.testing.assert_allclose(x_cancel, [2.0, 0.0, 1.0])

        # Unconsumed final-row underflow (no downstream recurrence reads row 0 / row n-1)
        # remains permitted by existing policy.
        x_final_back = backward_substitute([[1e140, 1e-140], [0.0, 1.0]], [0.0, 1e-140])
        self.assertEqual(x_final_back[0], 0.0)
        self.assertEqual(x_final_back[1], 1e-140)

        y_final_fwd = forward_substitute([[1.0, 0.0], [1e-140, 1e140]], [1e-140, 0.0])
        self.assertEqual(y_final_fwd[0], 1e-140)
        self.assertEqual(y_final_fwd[1], 0.0)

        # Unconsumed final-row boundary rounding (no downstream recurrence) also preserved.
        x_final_bdy = backward_substitute([[2.0, 0.0], [0.0, 1.0]], [_B2, 1.0])
        self.assertEqual(x_final_bdy[0], _P)
        self.assertEqual(x_final_bdy[1], 1.0)

    def test_caller_numpy_errstate_preserved(self) -> None:
        with np.errstate(all="raise"):
            before = np.geterr()
            with self.assertRaises(NumerionNumericalError):
                gaussian_solve([[1.0, _P], [_M, _P]], [0.0, _U])
            self.assertEqual(np.geterr(), before)

            with self.assertRaises(NumerionNumericalError):
                backward_substitute(
                    [[1.0, 1e140, 0.0], [0.0, 1e140, 1e-140], [0.0, 0.0, 1.0]],
                    [0.0, 0.0, 1e-140],
                )
            self.assertEqual(np.geterr(), before)

            res = backward_substitute([[_U, 1.0], [0.0, 2.0]], [_P, 2.0 * _P])
            self.assertEqual(res[1], _P)
            self.assertEqual(np.geterr(), before)


if __name__ == "__main__":
    unittest.main()
