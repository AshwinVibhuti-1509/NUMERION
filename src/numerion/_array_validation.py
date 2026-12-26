"""Internal NumPy array validation helpers for M02 dense linear algebra and interpolation.

All public M02 array entry points validate caller inputs *before* float64
coercion so that booleans, complex numbers, temporal dtypes (``timedelta64``,
``datetime64``), numeric strings, structured/void arrays, object-dtype arrays,
ragged sequences, and non-finite entries are deterministically rejected with
clear exception types, and caller-owned arrays are never aliased or mutated.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any

import numpy as np

from numerion.exceptions import NumerionNumericalError, NumerionValidationError

__all__ = [
    "make_readonly",
    "validate_bool_flag",
    "validate_max_nodes",
    "validate_non_negative_tol",
    "validate_real_array",
    "validate_rhs",
    "validate_square_matrix",
]

# Explicit real numeric NumPy dtype kinds: signed int ('i'), unsigned int ('u'), float ('f').
# Excludes boolean ('b'), complex ('c'), timedelta64 ('m'), datetime64 ('M'),
# object ('O'), bytes ('S'), unicode ('U'), and structured/void ('V').
_SUPPORTED_REAL_DTYPE_KINDS = frozenset({"i", "u", "f"})


def make_readonly(arr: np.ndarray) -> np.ndarray:
    """Mark a freshly owned NumPy array read-only and return it."""
    arr.flags.writeable = False
    return arr


def validate_bool_flag(value: Any, name: str) -> bool:
    """Validate a strict Python ``bool`` flag."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def validate_max_nodes(value: Any, name: str = "max_nodes") -> int:
    """Validate ``max_nodes`` as a strict integer ``>= 1`` (rejecting ``bool``)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    n = int(value)
    if n < 1:
        raise NumerionValidationError(f"{name} must be >= 1, got {n}.")
    return n


def validate_non_negative_tol(value: Any, name: str = "singular_tol") -> float:
    """Validate a finite real tolerance ``>= 0.0`` (rejecting ``bool``, ``complex``, temporal)."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real number, not complex.")
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}.")
    if not isinstance(value, (int, float, numbers.Real, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    try:
        tol = float(value)
    except OverflowError as exc:
        raise NumerionNumericalError(f"{name} overflowed float64 conversion.") from exc
    if not math.isfinite(tol):
        raise NumerionValidationError(f"{name} must be finite, got {tol!r}.")
    if tol < 0.0:
        raise NumerionValidationError(f"{name} must be >= 0.0, got {tol!r}.")
    return tol


def _validate_ndarray_dtype(arr: np.ndarray, name: str) -> None:
    """Whitelist real numeric NumPy dtypes (kinds ``i``, ``u``, ``f``) and reject all others."""
    dtype = arr.dtype
    kind = dtype.kind
    if kind == "b":
        raise TypeError(f"{name} must contain real numbers, not boolean values.")
    if kind == "c":
        raise TypeError(f"{name} must contain real numbers, not complex values.")
    if kind in {"m", "M"}:
        raise TypeError(f"{name} must contain real numeric values, not temporal dtype {dtype!r}.")
    if kind == "O":
        raise TypeError(f"{name} must not be an object-dtype array.")
    if kind == "V":
        raise TypeError(f"{name} must contain real numeric values, not structured dtype {dtype!r}.")
    if kind not in _SUPPORTED_REAL_DTYPE_KINDS:
        raise TypeError(f"{name} must contain real numeric values, got dtype {dtype!r}.")


def _inspect_nested_sequence(obj: Any, name: str) -> tuple[tuple[int, ...], Any]:
    """Recursively validate a Python sequence for shape uniformity and real scalar leaves.

    Returns ``(shape, nested_float_structure)`` while raising:
    - ``TypeError`` for bool, complex, temporal, string, bytes, object/structured ndarray,
      or non-real leaves
    - ``NumerionValidationError`` for ragged sequences or non-finite floats
    - ``NumerionNumericalError`` for Python integers or floats overflowing float64
    """
    if isinstance(obj, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a numeric array-like, not {type(obj).__name__}.")

    if isinstance(obj, np.ndarray):
        _validate_ndarray_dtype(obj, name)
        arr_f = _convert_validated_ndarray(obj, name)
        return arr_f.shape, arr_f

    if isinstance(obj, (list, tuple)) or (
        isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray))
    ):
        length = len(obj)
        if length == 0:
            return (0,), []
        first_shape, first_val = _inspect_nested_sequence(obj[0], name)
        items = [first_val]
        for elem in obj[1:]:
            elem_shape, elem_val = _inspect_nested_sequence(elem, name)
            if elem_shape != first_shape:
                raise NumerionValidationError(
                    f"{name} must be a rectangular (non-ragged) sequence; "
                    f"encountered inconsistent sub-shapes {first_shape} and {elem_shape}."
                )
            items.append(elem_val)
        return (length, *first_shape), items

    # Scalar leaf validation
    if isinstance(obj, (bool, np.bool_)):
        raise TypeError(f"{name} must contain real numbers, not bool.")
    if isinstance(obj, (complex, np.complexfloating)):
        raise TypeError(f"{name} must contain real numbers, not complex.")
    if isinstance(obj, (np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must contain real numbers, not {type(obj).__name__}.")
    if not isinstance(obj, (int, float, numbers.Real, np.integer, np.floating)):
        raise TypeError(f"{name} must contain real numbers, got {type(obj).__name__}.")
    if isinstance(obj, np.floating):
        with np.errstate(all="ignore"):
            orig_finite = bool(np.isfinite(obj))
        if not orig_finite:
            raise NumerionValidationError(f"{name} must contain only finite values, got {obj!r}.")
    try:
        with np.errstate(all="ignore"):
            val = float(obj)
    except OverflowError as exc:
        raise NumerionNumericalError(
            f"{name} contains a value that overflows float64 conversion."
        ) from exc
    if not math.isfinite(val):
        if isinstance(obj, np.floating):
            raise NumerionNumericalError(
                f"{name} contains a finite value that overflows float64 conversion."
            )
        raise NumerionValidationError(f"{name} must contain only finite values, got {val!r}.")
    return (), val


def _convert_validated_ndarray(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert an already-dtype-checked ndarray to a fresh finite float64 C-contiguous copy."""
    if arr.dtype.kind == "f":
        with np.errstate(all="ignore"):
            all_orig_finite = bool(np.all(np.isfinite(arr)))
        if not all_orig_finite:
            raise NumerionValidationError(f"{name} must contain only finite values.")
    # Convert to fresh float64 copy (never aliases caller memory)
    with np.errstate(all="ignore"):
        out = np.array(arr, dtype=np.float64, copy=True, order="C")
        all_out_finite = bool(np.all(np.isfinite(out)))
    if not all_out_finite:
        raise NumerionNumericalError(f"{name} overflowed float64 representation during conversion.")
    return out


def validate_real_array(
    obj: Any,
    name: str,
    *,
    allowed_ndims: tuple[int, ...] | None = None,
    allow_empty: bool = False,
) -> np.ndarray:
    """Validate an array-like input before float64 coercion and return a fresh owned copy.

    Parameters
    ----------
    obj:
        Real numeric array-like (``np.ndarray``, ``list``, ``tuple``, etc.).
    name:
        Parameter name for diagnostic messages.
    allowed_ndims:
        Optional tuple of permitted array dimensions (e.g. ``(2,)`` or ``(1, 2)``).
    allow_empty:
        If ``False`` (default), arrays with ``size == 0`` raise
        :class:`NumerionValidationError`.
    """
    if obj is None or isinstance(obj, (str, bytes, bytearray, dict, set, frozenset)):
        raise TypeError(f"{name} must be a real numeric array-like, got {type(obj).__name__}.")

    if isinstance(obj, np.ndarray):
        _validate_ndarray_dtype(obj, name)
        arr = _convert_validated_ndarray(obj, name)
    elif isinstance(obj, (list, tuple)) or isinstance(obj, Sequence):
        shape, nested = _inspect_nested_sequence(obj, name)
        with np.errstate(all="ignore"):
            arr = np.array(nested, dtype=np.float64, copy=True, order="C")
        if arr.shape != shape:
            arr = arr.reshape(shape)
    elif isinstance(obj, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real numeric array-like, not bool.")
    elif isinstance(obj, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real numeric array-like, not complex.")
    elif isinstance(obj, (np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be a real numeric array-like, not {type(obj).__name__}.")
    elif isinstance(obj, (int, float, numbers.Real, np.integer, np.floating)):
        if isinstance(obj, np.floating):
            with np.errstate(all="ignore"):
                orig_finite = bool(np.isfinite(obj))
            if not orig_finite:
                raise NumerionValidationError(
                    f"{name} must contain only finite values, got {obj!r}."
                )
        try:
            with np.errstate(all="ignore"):
                val = float(obj)
        except OverflowError as exc:
            raise NumerionNumericalError(f"{name} overflowed float64 conversion.") from exc
        if not math.isfinite(val):
            if isinstance(obj, np.floating):
                raise NumerionNumericalError(f"{name} overflowed float64 conversion.")
            raise NumerionValidationError(f"{name} must contain only finite values, got {val!r}.")
        arr = np.array(val, dtype=np.float64, copy=True)
    else:
        raise TypeError(f"{name} must be a real numeric array-like, got {type(obj).__name__}.")

    if allowed_ndims is not None and arr.ndim not in allowed_ndims:
        allowed_str = " or ".join(f"{d}D" for d in allowed_ndims)
        raise NumerionValidationError(
            f"{name} must be {allowed_str}, got {arr.ndim}D array with shape {arr.shape}."
        )

    if not allow_empty and arr.size == 0:
        raise NumerionValidationError(f"{name} must be non-empty, got shape {arr.shape}.")

    return arr


def validate_square_matrix(A: Any, name: str = "A") -> np.ndarray:
    """Validate a non-empty square 2D finite real float64 matrix ``(n, n)``."""
    arr = validate_real_array(A, name, allowed_ndims=(2,), allow_empty=False)
    rows, cols = arr.shape
    if rows != cols:
        raise NumerionValidationError(
            f"{name} must be a square 2D matrix, got shape ({rows}, {cols})."
        )
    return arr


def validate_rhs(b: Any, n: int, name: str = "b") -> tuple[np.ndarray, bool]:
    """Validate a right-hand side ``b`` of shape ``(n,)`` or ``(n, k)`` with ``k >= 1``.

    Returns ``(validated_array, is_1d)``.
    """
    arr = validate_real_array(b, name, allowed_ndims=(1, 2), allow_empty=False)
    if arr.shape[0] != n:
        raise NumerionValidationError(
            f"{name} leading dimension must match matrix order {n}, got shape {arr.shape}."
        )
    return arr, (arr.ndim == 1)
