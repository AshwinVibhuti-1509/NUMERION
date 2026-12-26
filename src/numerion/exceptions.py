"""Custom exception hierarchy for NUMERION (M01 scalar core + M02 dense linear algebra).

Design policy:
- Wrong Python argument types (e.g., non-callable, ``bool``, ``complex``,
  numeric strings, object arrays) raise standard ``TypeError``.
- Invalid argument values, domains, shapes, tolerances, or preconditions raise
  ``NumerionValidationError`` (which inherits from both ``NumerionError``
  and ``ValueError``).
- Numerical breakdowns in direct solvers or arithmetic utilities raise
  ``NumerionNumericalError`` or its subclasses ``NonFiniteEvaluationError``
  and ``SingularMatrixError``.
- User-callback exceptions propagate unmodified.
"""

from __future__ import annotations

__all__ = [
    "NumerionError",
    "NumerionValidationError",
    "NumerionNumericalError",
    "NonFiniteEvaluationError",
    "SingularMatrixError",
]


class NumerionError(Exception):
    """Base exception for all NUMERION-specific errors."""


class NumerionValidationError(NumerionError, ValueError):
    """Invalid argument value, domain, tolerance, or mathematical precondition."""


class NumerionNumericalError(NumerionError):
    """Numerical breakdown such as non-finite arithmetic, grid collapse, or overflow."""


class NonFiniteEvaluationError(NumerionNumericalError):
    """Non-finite (NaN or +/-inf) value produced by a user callback in a direct solver."""


class SingularMatrixError(NumerionNumericalError):
    """Exact or tolerance-triggered matrix singularity encountered in direct linear algebra."""
