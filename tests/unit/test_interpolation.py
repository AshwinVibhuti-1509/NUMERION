"""Unit tests for numerion.interpolation.BarycentricInterpolator."""

from __future__ import annotations

import math
import unittest

import numpy as np

from numerion import (
    BarycentricInterpolator,
    NumerionValidationError,
)


class TestBarycentricInterpolator(unittest.TestCase):
    def test_single_node_constant_interpolant(self) -> None:
        interp = BarycentricInterpolator([2.5], [-7.25])
        self.assertEqual(interp.domain, (2.5, 2.5))
        np.testing.assert_array_equal(interp.weights, [1.0])
        self.assertEqual(interp(2.5), -7.25)
        with self.assertRaises(NumerionValidationError):
            interp(2.6)

        interp_ext = BarycentricInterpolator([2.5], [-7.25], allow_extrapolation=True)
        self.assertEqual(interp_ext(100.0), -7.25)
        out = interp_ext([[0.0, 1.0], [2.5, -5.0]])
        assert isinstance(out, np.ndarray)
        self.assertEqual(out.shape, (2, 2))
        np.testing.assert_array_equal(out, np.full((2, 2), -7.25))

    def test_exact_polynomial_recovery_and_unsorted_order_preservation(self) -> None:
        # Unsorted nodes; exact degree-4 polynomial
        nodes = [3.0, -1.0, 2.0, 0.0, -2.0]
        poly = lambda x: 2.0 * x**4 - 3.0 * x**3 + 0.5 * x**2 - x + 4.0  # noqa: E731
        values = [poly(x) for x in nodes]

        interp = BarycentricInterpolator(nodes, values)
        np.testing.assert_array_equal(interp.nodes, np.array(nodes))
        np.testing.assert_array_equal(interp.values, np.array(values))
        self.assertEqual(interp.domain, (-2.0, 3.0))
        self.assertFalse(interp.nodes.flags.writeable)
        self.assertFalse(interp.values.flags.writeable)
        self.assertFalse(interp.weights.flags.writeable)

        qs = np.linspace(-2.0, 3.0, 51)
        got = interp(qs)
        expected = np.array([poly(float(q)) for q in qs])
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    def test_duplicate_detection_after_float64_conversion(self) -> None:
        with self.assertRaises(NumerionValidationError):
            BarycentricInterpolator([1.0, 2.0, 1.0], [0.0, 1.0, 0.0])
        # -0.0 and +0.0 collide in float64
        with self.assertRaises(NumerionValidationError):
            BarycentricInterpolator([-0.0, 0.0, 1.0], [1.0, 2.0, 3.0])
        # Large distinct integers that round to the same float64
        big = 2**60
        with self.assertRaises(NumerionValidationError):
            BarycentricInterpolator([big, big + 1], [1.0, 2.0])

    def test_exact_node_hit_and_near_node_scaled_evaluation(self) -> None:
        nodes = np.array([0.0, 1.0, 2.0, 3.0])
        values = np.array([1.0, 2.0, 5.0, 10.0])  # x^2 + 1
        interp = BarycentricInterpolator(nodes, values)

        for xj, yj in zip(nodes, values, strict=True):
            self.assertEqual(interp(float(xj)), float(yj))

        # Near-node evaluation at machine epsilon and subnormal distance
        near1 = math.nextafter(1.0, 2.0)
        self.assertAlmostEqual(float(interp(near1)), near1**2 + 1.0, places=14)
        near0 = 1e-320  # subnormal distance from node 0.0
        val0 = float(interp(near0))
        self.assertTrue(math.isfinite(val0))
        self.assertAlmostEqual(val0, 1.0, places=14)

    def test_extrapolation_policy_and_max_nodes(self) -> None:
        interp = BarycentricInterpolator([0.0, 1.0, 2.0], [0.0, 1.0, 4.0])
        with self.assertRaises(NumerionValidationError):
            interp(-0.001)
        with self.assertRaises(NumerionValidationError):
            interp([0.5, 2.001])

        interp_ext = BarycentricInterpolator(
            [0.0, 1.0, 2.0], [0.0, 1.0, 4.0], allow_extrapolation=True
        )
        self.assertAlmostEqual(float(interp_ext(3.0)), 9.0, places=13)
        self.assertAlmostEqual(float(interp_ext(-2.0)), 4.0, places=13)

        with self.assertRaises(NumerionValidationError):
            BarycentricInterpolator([0.0, 1.0, 2.0], [0.0, 1.0, 4.0], max_nodes=2)
        with self.assertRaises(NumerionValidationError):
            BarycentricInterpolator([0.0], [1.0], max_nodes=0)
        with self.assertRaises(TypeError):
            BarycentricInterpolator([0.0], [1.0], max_nodes=True)  # type: ignore[arg-type]

    def test_batch_shape_preservation_and_large_chebyshev_nodes(self) -> None:
        n = 150
        k = np.arange(n)
        nodes = np.cos((2 * k + 1) * np.pi / (2 * n))
        values = 1.0 / (1.0 + 25.0 * nodes**2)
        interp = BarycentricInterpolator(nodes, values)

        grid = np.linspace(-0.99, 0.99, 24).reshape(2, 3, 4)
        out = interp(grid)
        assert isinstance(out, np.ndarray)
        self.assertEqual(out.shape, (2, 3, 4))
        expected = 1.0 / (1.0 + 25.0 * grid**2)
        np.testing.assert_allclose(out, expected, rtol=1e-11, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
