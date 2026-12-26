"""Internal scalar and argument validation utilities for NUMERION M01.

All validators enforce strict IEEE-754 binary64 scalar typing:
- ``bool`` is explicitly rejected with ``TypeError`` (even though ``bool``
  subclasses ``int`` in Python).
- ``complex`` and non-real objects are rejected with ``TypeError``.
- Finite real values (``int`` or ``float``, or ``numbers.Real`` subclasses
  other than ``bool``) are coerced to built-in ``float``.
"""

from __future__ import annotations

import math
import numbers
from typing import Any

from numerion.exceptions import NumerionValidationError

__all__ = [
    "validate_callable",
    "validate_bool",
    "validate_positive_int",
    "validate_real_scalar",
    "validate_finite_float",
    "validate_callback_output",
    "validate_tolerances",
]


def validate_callable(obj: Any, name: str) -> None:
    """Ensure ``obj`` is callable; otherwise raise ``TypeError``."""
    if not callable(obj):
        raise TypeError(f"{name} must be callable, got {type(obj).__name__}.")


def validate_bool(value: Any, name: str) -> bool:
    """Ensure ``value`` is strictly a ``bool``; otherwise raise ``TypeError``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def validate_positive_int(
    value: Any,
    name: str,
    *,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    """Validate an integer parameter (rejecting ``bool``) within ``[minimum, maximum]``."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer (not bool), got {type(value).__name__}.")
    int_val = int(value)
    if int_val < minimum:
        raise NumerionValidationError(f"{name} must be >= {minimum}, got {int_val}.")
    if maximum is not None and int_val > maximum:
        raise NumerionValidationError(f"{name} must be <= {maximum}, got {int_val}.")
    return int_val


def validate_real_scalar(value: Any, name: str) -> float:
    """Coerce a real scalar (rejecting ``bool`` and ``complex``) to Python ``float``.

    Note: ``int`` values outside IEEE-754 binary64 range raise ``OverflowError``
    during ``float(value)`` conversion, which is mapped to ``NumerionValidationError``.
    Non-finite floats (NaN/inf) are allowed by this helper; use
    :func:`validate_finite_float` when finiteness is required.
    """
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number (not bool), got bool.")
    if isinstance(value, complex) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        return float(value)
    except OverflowError as exc:
        raise NumerionValidationError(f"{name} overflows IEEE-754 binary64 float range.") from exc


def validate_finite_float(value: Any, name: str) -> float:
    """Validate that ``value`` is a finite real scalar and return it as ``float``."""
    fval = validate_real_scalar(value, name)
    if not math.isfinite(fval):
        raise NumerionValidationError(f"{name} must be finite, got {fval!r}.")
    return fval


def validate_callback_output(value: Any, callback_name: str) -> float:
    """Validate a user callback's scalar return value.

    Rejects ``bool``, ``complex``, and non-real types with ``TypeError``.
    Permits non-finite ``float`` values (``NaN``, ``+/-inf``) so callers can
    handle them according to solver-specific contracts (structured status in
    iterative solvers, ``NonFiniteEvaluationError`` in direct solvers).
    An oversized ``int`` that overflows float64 is mapped to ``+/-inf`` so it
    is handled consistently as a non-finite evaluation rather than an unhandled
    ``OverflowError``.
    """
    if isinstance(value, bool):
        raise TypeError(f"{callback_name} returned bool; expected a real scalar float.")
    if isinstance(value, complex) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{callback_name} returned {type(value).__name__}; expected a real scalar float."
        )
    try:
        return float(value)
    except OverflowError:
        return math.copysign(math.inf, 1.0 if value > 0 else -1.0)


def validate_tolerances(
    atol: Any,
    rtol: Any,
    ftol: Any,
) -> tuple[float, float, float | None]:
    """Validate individual root-finding tolerances ``atol``, ``rtol``, and ``ftol``.

    Rules (NU-D006 / NU-D014):
    - ``atol`` and ``rtol`` are validated individually: finite and ``>= 0.0``.
    - At least one of ``atol`` or ``rtol`` must be strictly positive.
    - ``ftol`` is optional (``None``); when provided, it must be finite and ``> 0.0``.
    """
    atol_f = validate_finite_float(atol, "atol")
    rtol_f = validate_finite_float(rtol, "rtol")

    if atol_f < 0.0:
        raise NumerionValidationError(f"atol must be >= 0.0, got {atol_f!r}.")
    if rtol_f < 0.0:
        raise NumerionValidationError(f"rtol must be >= 0.0, got {rtol_f!r}.")
    if atol_f == 0.0 and rtol_f == 0.0:
        raise NumerionValidationError("At least one of atol or rtol must be > 0.0.")

    ftol_f: float | None
    if ftol is None:
        ftol_f = None
    else:
        ftol_f = validate_finite_float(ftol, "ftol")
        if ftol_f <= 0.0:
            raise NumerionValidationError(f"ftol must be > 0.0 when provided, got {ftol_f!r}.")

    return atol_f, rtol_f, ftol_f
