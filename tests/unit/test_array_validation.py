"""Unit tests for M02 array validation before float64 coercion."""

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
    normalized_backward_error,
    residual,
)


class TestArrayValidation(unittest.TestCase):
    def test_rejects_booleans_and_bool_arrays(self) -> None:
        with self.assertRaises(TypeError):
            lu_factor(np.array([[True, False], [False, True]], dtype=bool))
        with self.assertRaises(TypeError):
            lu_factor([[True, 0.0], [0.0, 1.0]])
        with self.assertRaises(TypeError):
            gaussian_solve([[1.0, 0.0], [0.0, 1.0]], [True, False])
        with self.assertRaises(TypeError):
            BarycentricInterpolator([0.0, 1.0], [True, False])
        with self.assertRaises(TypeError):
            lu_factor([[1.0]], singular_tol=True)  # type: ignore[arg-type]

    def test_rejects_complex_arrays_and_scalars(self) -> None:
        with self.assertRaises(TypeError):
            lu_factor(np.array([[1 + 0j, 0j], [0j, 1 + 0j]]))
        with self.assertRaises(TypeError):
            lu_factor([[1 + 2j, 0.0], [0.0, 1.0]])
        with self.assertRaises(TypeError):
            BarycentricInterpolator([0.0, 1.0], [1.0 + 0j, 2.0 + 0j])
        with self.assertRaises(TypeError):
            residual([[1.0]], [1.0], [1.0 + 0j])

    def test_rejects_numeric_strings_and_object_arrays(self) -> None:
        with self.assertRaises(TypeError):
            lu_factor([["1.0", "0.0"], ["0.0", "1.0"]])
        with self.assertRaises(TypeError):
            lu_factor(np.array([["1.0", "0.0"], ["0.0", "1.0"]]))
        with self.assertRaises(TypeError):
            lu_factor(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=object))
        with self.assertRaises(TypeError):
            BarycentricInterpolator(np.array([0.0, 1.0], dtype=object), [1.0, 2.0])
        with self.assertRaises(TypeError):
            gaussian_solve("1234", [1.0])

    def test_rejects_ragged_sequences(self) -> None:
        with self.assertRaises(NumerionValidationError):
            lu_factor([[1.0, 2.0], [3.0]])
        with self.assertRaises(NumerionValidationError):
            gaussian_solve([[1.0, 0.0], [0.0, 1.0]], [[1.0, 2.0], [3.0]])

    def test_rejects_nan_inf_and_float64_overflow(self) -> None:
        with self.assertRaises(NumerionValidationError):
            lu_factor([[1.0, math.nan], [0.0, 1.0]])
        with self.assertRaises(NumerionValidationError):
            lu_factor([[1.0, math.inf], [0.0, 1.0]])
        with self.assertRaises(NumerionValidationError):
            BarycentricInterpolator([0.0, math.nan], [1.0, 2.0])
        with self.assertRaises(NumerionNumericalError):
            lu_factor([[10**400, 0], [0, 1]])
        with self.assertRaises(NumerionNumericalError):
            BarycentricInterpolator([0, 1], [0, 10**400])

    def test_rejects_empty_and_invalid_dimensions(self) -> None:
        with self.assertRaises(NumerionValidationError):
            lu_factor([])
        with self.assertRaises(NumerionValidationError):
            lu_factor(np.empty((0, 0)))
        with self.assertRaises(NumerionValidationError):
            lu_factor([1.0, 2.0, 3.0])
        with self.assertRaises(NumerionValidationError):
            lu_factor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        with self.assertRaises(NumerionValidationError):
            gaussian_solve([[1.0, 0.0], [0.0, 1.0]], np.empty((2, 0)))
        with self.assertRaises(NumerionValidationError):
            gaussian_solve([[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0, 3.0])
        with self.assertRaises(NumerionValidationError):
            gaussian_solve([[1.0, 0.0], [0.0, 1.0]], np.ones((2, 1, 1)))
        with self.assertRaises(NumerionValidationError):
            normalized_backward_error([[1.0, 0.0], [0.0, 1.0]], [1.0, 2.0], [[1.0], [2.0]])

    def test_caller_inputs_preserved_unchanged(self) -> None:
        A = np.array([[0.0, 2.0, 1.0], [1.0, -2.0, -3.0], [-1.0, 1.0, 2.0]], dtype=np.float64)
        b = np.array([-8.0, 0.0, 3.0], dtype=np.float64)
        A_orig = A.copy()
        b_orig = b.copy()
        res = gaussian_solve(A, b)
        np.testing.assert_array_equal(A, A_orig)
        np.testing.assert_array_equal(b, b_orig)
        self.assertFalse(res.solution.flags.writeable)


if __name__ == "__main__":
    unittest.main()
