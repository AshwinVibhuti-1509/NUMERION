"""Unit tests for NUMERION M01 exception hierarchy and scalar validation."""

from __future__ import annotations

import math
import unittest

from numerion import (
    NonFiniteEvaluationError,
    NumerionError,
    NumerionNumericalError,
    NumerionValidationError,
    absolute_error,
    bisect,
    estimate_convergence_order,
    newton,
    relative_error,
    secant,
    simpson,
    trapezoidal,
)


class TestExceptionHierarchy(unittest.TestCase):
    def test_hierarchy_relationships(self) -> None:
        self.assertTrue(issubclass(NumerionValidationError, NumerionError))
        self.assertTrue(issubclass(NumerionValidationError, ValueError))
        self.assertTrue(issubclass(NumerionNumericalError, NumerionError))
        self.assertTrue(issubclass(NonFiniteEvaluationError, NumerionNumericalError))
        self.assertTrue(issubclass(NonFiniteEvaluationError, NumerionError))

    def test_m02_singular_matrix_error_exposed_in_hierarchy(self) -> None:
        import numerion
        import numerion.exceptions as exc_mod

        self.assertTrue(hasattr(numerion, "SingularMatrixError"))
        self.assertTrue(hasattr(exc_mod, "SingularMatrixError"))
        self.assertTrue(issubclass(numerion.SingularMatrixError, NumerionNumericalError))
        self.assertTrue(issubclass(numerion.SingularMatrixError, NumerionError))


class TestValidationAndTypes(unittest.TestCase):
    def test_bool_and_complex_rejected_with_type_error(self) -> None:
        f = lambda x: x - 1.0  # noqa: E731
        df = lambda x: 1.0  # noqa: E731

        for bad in (True, False, 1 + 2j, "1.0", None):
            with self.assertRaises(TypeError):
                bisect(f, bad, 2.0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                newton(f, df, bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                secant(f, bad, 2.0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                trapezoidal(f, bad, 2.0, 4)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                simpson(f, bad, 2.0, 4)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                absolute_error(bad, 1.0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                relative_error(bad, 1.0)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            bisect(f, 0.0, 2.0, max_iter=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            trapezoidal(f, 0.0, 1.0, True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            bisect(f, 0.0, 2.0, record_trace=1)  # type: ignore[arg-type]

    def test_non_callable_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bisect(123, 0.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            newton(lambda x: x, "not_callable", 0.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            secant(None, 0.0, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            trapezoidal(42, 0.0, 1.0, 2)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            simpson(42, 0.0, 1.0, 2)  # type: ignore[arg-type]

    def test_callback_returning_bool_or_complex_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            bisect(lambda x: True, 0.0, 1.0)  # type: ignore[arg-type,return-value]
        with self.assertRaises(TypeError):
            newton(lambda x: 1j, lambda x: 1.0, 0.5)  # type: ignore[arg-type,return-value]
        with self.assertRaises(TypeError):
            trapezoidal(
                lambda x: complex(x, 1.0),
                0.0,
                1.0,
                2,  # type: ignore[arg-type,return-value]
            )

    def test_user_callback_exception_propagates_unmodified(self) -> None:
        class CustomCallbackError(RuntimeError):
            pass

        def boom(x: float) -> float:
            raise CustomCallbackError("boom")

        with self.assertRaises(CustomCallbackError):
            bisect(boom, 0.0, 1.0)
        with self.assertRaises(CustomCallbackError):
            newton(boom, lambda x: 1.0, 0.5)
        with self.assertRaises(CustomCallbackError):
            secant(boom, 0.0, 1.0)
        with self.assertRaises(CustomCallbackError):
            trapezoidal(boom, 0.0, 1.0, 4)
        with self.assertRaises(CustomCallbackError):
            simpson(boom, 0.0, 1.0, 4)

    def test_tolerance_validation(self) -> None:
        f = lambda x: x - 1.0  # noqa: E731
        for kwargs in (
            {"atol": -1e-12, "rtol": 1e-12},
            {"atol": 1e-12, "rtol": -1e-12},
            {"atol": 0.0, "rtol": 0.0},
            {"atol": math.nan, "rtol": 1e-12},
            {"atol": math.inf, "rtol": 1e-12},
            {"atol": 1e-12, "rtol": math.inf},
            {"atol": 1e-12, "rtol": 1e-12, "ftol": 0.0},
            {"atol": 1e-12, "rtol": 1e-12, "ftol": -1e-6},
            {"atol": 1e-12, "rtol": 1e-12, "ftol": math.nan},
        ):
            with self.assertRaises(NumerionValidationError):
                bisect(f, 0.0, 2.0, **kwargs)  # type: ignore[arg-type]

    def test_convergence_order_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            estimate_convergence_order("12", [0.1, 0.05])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
