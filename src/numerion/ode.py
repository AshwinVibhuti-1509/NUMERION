"""Explicit fixed-step ODE solvers for NUMERION (M03 — ``0.3.0-dev``).

Implements three explicit classical fixed-step initial-value problem (IVP)
integrators for real binary64 scalar and 1D vector systems ``dy/dt = f(t, y)``:

- :func:`euler` — explicit forward Euler method (1 stage, 1 evaluation/step).
- :func:`rk2` — explicit midpoint Runge-Kutta method (2 stages, 2 evaluations/step).
- :func:`rk4` — classical four-stage Runge-Kutta method (4 stages, 4 evaluations/step).

Design policies (D-01, D-02, D-03, D-05, D-08, D-09):
- Explicit classical recurrences with zero delegation to external ODE solvers.
- Full input validation before any callback invocation, including on zero-length
  intervals (``t0 == t1``).
- Predetermined fixed time grid with pinned endpoints ``t[0] = t0`` and
  ``t[-1] = t1``, strict forward/backward monotonicity, M01-consistent 0.1%
  relative spacing-distortion guard, and overflow-safe interior midpoint
  validation for RK2 and RK4.
- Local signed step ``dt_i = t[i + 1] - t[i]`` drives each recurrence while
  ``ODEResult.step_size`` records the nominal signed step ``h``.
- Isolated read-only callback state snapshots and copied validated derivatives.
- Unmodified propagation of user callback exceptions (callbacks are never run
  inside internal ``np.errstate`` suppression).
- Exact function-evaluation counters and owned read-only valid-prefix failure
  results (``NON_FINITE_DERIVATIVE``, ``NON_FINITE_STATE``).
- Guarded exponent-balanced arithmetic fallback and normal/subnormal boundary
  integrity checks (``<= sys.float_info.min``) without introducing arbitrary-
  precision production integration.
"""

from __future__ import annotations

import math
import numbers
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any

import numpy as np

from numerion._array_validation import make_readonly
from numerion.exceptions import NumerionNumericalError, NumerionValidationError

__all__ = [
    "ODETerminationReason",
    "ODEResult",
    "euler",
    "rk2",
    "rk4",
]

_SUPPORTED_REAL_DTYPE_KINDS = frozenset({"i", "u", "f"})
_GRID_DISTORTION_RTOL: float = 1e-3
_DBL_MIN: float = sys.float_info.min
_SAFE_MIN: float = 1e-150
_SAFE_MAX: float = 1e150


class ODETerminationReason(Enum):
    """Structured termination reasons for fixed-step ODE solvers."""

    COMPLETED = "completed"
    ZERO_LENGTH_INTERVAL = "zero_length_interval"
    NON_FINITE_DERIVATIVE = "non_finite_derivative"
    NON_FINITE_STATE = "non_finite_state"


@dataclass(frozen=True)
class ODEResult:
    """Structured result returned by :func:`euler`, :func:`rk2`, and :func:`rk4`.

    Returned ``t`` and ``y`` arrays are freshly owned float64 NumPy arrays
    marked read-only (``writeable = False``) as a defensive guard against
    accidental caller mutation.
    """

    t: np.ndarray
    y: np.ndarray
    success: bool
    steps_taken: int
    function_evaluations: int
    step_size: float
    termination_reason: ODETerminationReason


# ---------------------------------------------------------------------------
# Input & derivative validation helpers
# ---------------------------------------------------------------------------


def _validate_positive_int(value: Any, name: str) -> int:
    """Validate a strict positive integer, rejecting booleans and temporal types."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a positive int, not bool.")
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be a positive int, not {type(value).__name__}.")
    if not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive int, got {type(value).__name__}.")
    n = int(value)
    if n < 1:
        raise NumerionValidationError(f"{name} must be >= 1, got {n}.")
    return n


def _validate_ndarray_real_dtype(arr: np.ndarray, name: str) -> None:
    """Whitelist real numeric NumPy dtype kinds ``{'i', 'u', 'f'}``."""
    kind = arr.dtype.kind
    if kind == "b":
        raise TypeError(f"{name} must contain real numbers, not boolean values.")
    if kind == "c":
        raise TypeError(f"{name} must contain real numbers, not complex values.")
    if kind in {"m", "M"}:
        raise TypeError(
            f"{name} must contain real numeric values, not temporal dtype {arr.dtype!r}."
        )
    if kind == "O":
        raise TypeError(f"{name} must not be an object-dtype array.")
    if kind == "V":
        raise TypeError(
            f"{name} must contain real numeric values, not structured dtype {arr.dtype!r}."
        )
    if kind not in _SUPPORTED_REAL_DTYPE_KINDS:
        raise TypeError(f"{name} must contain real numeric values, got dtype {arr.dtype!r}.")


def _convert_real_scalar(value: Any, name: str, *, allow_nonfinite: bool = False) -> float:
    """Validate and convert a real scalar (or 0-D real ndarray) to Python float.

    Raises:
    - ``TypeError`` for bool, complex, temporal, str/bytes, or non-real types.
    - ``NumerionValidationError`` for non-finite values (unless ``allow_nonfinite``).
    - ``NumerionNumericalError`` when a finite wider value overflows float64.
    """
    if isinstance(value, np.ndarray):
        _validate_ndarray_real_dtype(value, name)
        if value.ndim != 0:
            raise NumerionValidationError(
                f"{name} must be a real scalar or 0-D array, got shape {value.shape}."
            )
        value = value.item()

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    if isinstance(value, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real number, not complex.")
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}.")
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}.")
    if not isinstance(value, (int, float, numbers.Real, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")

    orig_finite = True
    if isinstance(value, (float, np.floating)):
        with np.errstate(all="ignore"):
            orig_finite = bool(np.isfinite(value))
        if not orig_finite:
            if allow_nonfinite:
                return float(value)
            raise NumerionValidationError(f"{name} must be finite, got {value!r}.")

    try:
        with np.errstate(all="ignore"):
            fval = float(value)
    except OverflowError as exc:
        raise NumerionNumericalError(f"{name} overflowed float64 conversion.") from exc

    if orig_finite and not math.isfinite(fval):
        raise NumerionNumericalError(f"{name} overflowed float64 conversion.")
    if not allow_nonfinite and not math.isfinite(fval):
        raise NumerionValidationError(f"{name} must be finite, got {fval!r}.")
    if orig_finite and value != 0:
        if fval == 0.0:
            raise NumerionNumericalError(
                f"{name} underflowed from a nonzero value to 0.0 during float64 conversion."
            )
        if abs(fval) <= _DBL_MIN:
            if isinstance(value, np.floating) and value.dtype.itemsize > 8:
                if type(value)(fval) != value:
                    raise NumerionNumericalError(
                        f"{name} rounded inexactly at or below the binary64 "
                        "normal/subnormal boundary during float64 conversion."
                    )
            elif isinstance(value, Fraction):
                if Fraction(fval) != value:
                    raise NumerionNumericalError(
                        f"{name} rounded inexactly at or below the binary64 "
                        "normal/subnormal boundary during float64 conversion."
                    )
    return fval


def _exact_real_ratio(value: Any) -> tuple[int, int] | None:
    """Return exact ``(numerator, denominator)`` for a validated finite real scalar."""
    if isinstance(value, (int, np.integer)):
        return int(value), 1
    if isinstance(value, Fraction):
        return int(value.numerator), int(value.denominator)
    if isinstance(value, float):
        return value.as_integer_ratio()
    if isinstance(value, np.floating):
        ratio_fn = getattr(value, "as_integer_ratio", None)
        if callable(ratio_fn):
            try:
                num, den = ratio_fn()
                return int(num), int(den)
            except Exception:
                pass
        if value.dtype.itemsize <= 8:
            return float(value).as_integer_ratio()
        with np.errstate(all="ignore"):
            if value == 0:
                return 0, 1
            mant, exp = np.frexp(value)
            prec = int(np.finfo(value.dtype).nmant) + 1
            scaled = np.ldexp(mant, prec)
            num_i = int(round(float(scaled))) if prec <= 53 else int(scaled)
            shift = int(exp) - prec
            if shift >= 0:
                return num_i << shift, 1
            return num_i, 1 << (-shift)
    ratio_fn = getattr(value, "as_integer_ratio", None)
    if callable(ratio_fn):
        try:
            num, den = ratio_fn()
            if isinstance(num, int) and isinstance(den, int) and den > 0:
                return num, den
        except Exception:
            return None
    return None


def _raw_endpoints_distinct(raw0: Any, raw1: Any) -> bool:
    """Return True iff two validated finite real endpoints are mathematically distinct.

    Uses exact integer-ratio comparison without converting either endpoint to float64.
    Rejects unusual real types whose exact coordinate ratio cannot be established.
    """
    v0 = raw0.item() if isinstance(raw0, np.ndarray) and raw0.ndim == 0 else raw0
    v1 = raw1.item() if isinstance(raw1, np.ndarray) and raw1.ndim == 0 else raw1
    r0 = _exact_real_ratio(v0)
    r1 = _exact_real_ratio(v1)
    if r0 is None or r1 is None:
        raise NumerionNumericalError(
            "t_span endpoint equality could not be established reliably for the provided type."
        )
    return int(r0[0]) * int(r1[1]) != int(r1[0]) * int(r0[1])


def _validate_t_span(t_span: Any) -> tuple[float, float]:
    """Validate ``t_span`` as a 2-element real finite sequence or 1D array."""
    if isinstance(t_span, (str, bytes, bytearray)):
        raise TypeError(f"t_span must be a 2-element sequence, not {type(t_span).__name__}.")
    if isinstance(t_span, np.ndarray):
        _validate_ndarray_real_dtype(t_span, "t_span")
        if t_span.ndim != 1 or t_span.shape != (2,):
            raise NumerionValidationError(
                f"t_span must be 1D of length 2, got shape {t_span.shape}."
            )
        raw0, raw1 = t_span[0], t_span[1]
    elif isinstance(t_span, Sequence):
        if len(t_span) != 2:
            raise NumerionValidationError(f"t_span must have length 2, got {len(t_span)}.")
        raw0, raw1 = t_span[0], t_span[1]
    else:
        raise TypeError(f"t_span must be a 2-element sequence, got {type(t_span).__name__}.")
    t0 = _convert_real_scalar(raw0, "t_span[0]")
    t1 = _convert_real_scalar(raw1, "t_span[1]")
    if t0 == t1 and _raw_endpoints_distinct(raw0, raw1):
        raise NumerionNumericalError(
            "t_span endpoints are distinct but collapsed to the same float64 coordinate."
        )
    return t0, t1


def _validate_1d_real_vector(
    obj: Any,
    name: str,
    *,
    allow_nonfinite: bool = False,
) -> np.ndarray:
    """Validate a nonempty 1D real array or flat sequence into a fresh float64 array."""
    if isinstance(obj, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a 1D real vector, not {type(obj).__name__}.")
    if isinstance(obj, np.ndarray):
        _validate_ndarray_real_dtype(obj, name)
        if obj.ndim != 1:
            raise NumerionValidationError(f"{name} must be 1D, got {obj.ndim}D shape {obj.shape}.")
        if obj.size == 0:
            raise NumerionValidationError(f"{name} must be non-empty.")
        with np.errstate(all="ignore"):
            orig_finite = np.isfinite(obj)
            out = np.array(obj, dtype=np.float64, copy=True)
            conv_finite = np.isfinite(out)
        if bool(np.any(orig_finite & ~conv_finite)):
            raise NumerionNumericalError(f"{name} contains values that overflow float64.")
        if not allow_nonfinite and not bool(np.all(conv_finite)):
            raise NumerionValidationError(f"{name} must contain only finite values.")
        if obj.dtype.kind == "f" and obj.dtype.itemsize > 8:
            with np.errstate(all="ignore"):
                orig_nz = obj != 0
                if bool(np.any(orig_finite & orig_nz & (out == 0.0))):
                    raise NumerionNumericalError(
                        f"{name} contains nonzero values that underflowed to 0.0 "
                        "during float64 conversion."
                    )
                bmask = orig_finite & orig_nz & (np.abs(out) <= _DBL_MIN)
                if bool(np.any(bmask)) and not bool(
                    np.all(obj[bmask] == out[bmask].astype(obj.dtype))
                ):
                    raise NumerionNumericalError(
                        f"{name} contains values that rounded inexactly at or below "
                        "the binary64 normal/subnormal boundary during float64 conversion."
                    )
        return out

    if isinstance(obj, Sequence):
        if len(obj) == 0:
            raise NumerionValidationError(f"{name} must be non-empty.")
        vals: list[float] = []
        for idx, elem in enumerate(obj):
            if isinstance(elem, (list, tuple, np.ndarray)) and not (
                isinstance(elem, np.ndarray) and elem.ndim == 0
            ):
                if isinstance(elem, np.ndarray):
                    _validate_ndarray_real_dtype(elem, f"{name}[{idx}]")
                raise NumerionValidationError(f"{name} must be 1D (non-nested, non-ragged).")
            vals.append(
                _convert_real_scalar(elem, f"{name}[{idx}]", allow_nonfinite=allow_nonfinite)
            )
        return np.array(vals, dtype=np.float64)

    raise TypeError(f"{name} must be a 1D real vector, got {type(obj).__name__}.")


def _validate_initial_state(y0: Any) -> tuple[bool, int, float | np.ndarray]:
    """Validate ``y0`` as either a real scalar/0-D array or a nonempty 1D real vector.

    Returns ``(is_scalar, dim, validated_state)``. A length-1 vector remains a
    vector (``is_scalar = False, dim = 1``).
    """
    if isinstance(y0, (bool, np.bool_)):
        raise TypeError("y0 must be a real scalar or 1D real vector, not bool.")
    if isinstance(y0, (complex, np.complexfloating)):
        raise TypeError("y0 must be a real scalar or 1D real vector, not complex.")
    if isinstance(y0, (np.timedelta64, np.datetime64)):
        raise TypeError(f"y0 must be a real scalar or 1D real vector, not {type(y0).__name__}.")
    if isinstance(y0, (str, bytes, bytearray)):
        raise TypeError(f"y0 must be a real scalar or 1D real vector, not {type(y0).__name__}.")

    if isinstance(y0, np.ndarray):
        _validate_ndarray_real_dtype(y0, "y0")
        if y0.ndim == 0:
            return True, 1, _convert_real_scalar(y0, "y0")
        if y0.ndim == 1:
            vec = _validate_1d_real_vector(y0, "y0")
            return False, int(vec.shape[0]), vec
        raise NumerionValidationError(
            f"y0 must be a scalar or 1D vector, got {y0.ndim}D shape {y0.shape}."
        )

    if isinstance(y0, (int, float, numbers.Real, np.integer, np.floating)):
        return True, 1, _convert_real_scalar(y0, "y0")

    if isinstance(y0, Sequence):
        vec = _validate_1d_real_vector(y0, "y0")
        return False, int(vec.shape[0]), vec

    raise TypeError(f"y0 must be a real scalar or 1D real vector, got {type(y0).__name__}.")


def _validate_derivative_scalar(raw: Any) -> tuple[float, bool]:
    """Validate a scalar derivative returned by ``f(t, y)``.

    Returns ``(val, is_finite)``. Rejects wrong types with ``TypeError``,
    vector/sequence shapes (including length-1 vectors) with
    ``NumerionValidationError``, and finite float64 overflow with
    ``NumerionNumericalError``.
    """
    if isinstance(raw, np.ndarray):
        _validate_ndarray_real_dtype(raw, "f(t, y)")
        if raw.ndim != 0:
            raise NumerionValidationError(
                f"Scalar IVP derivative must be a scalar or 0-D array, got shape {raw.shape}."
            )
    elif isinstance(raw, (list, tuple)) or (
        isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray))
    ):
        raise NumerionValidationError(
            "Scalar IVP derivative must be a real scalar, not a sequence or vector."
        )
    val = _convert_real_scalar(raw, "f(t, y)", allow_nonfinite=True)
    return val, math.isfinite(val)


def _validate_derivative_vector(raw: Any, dim: int) -> tuple[np.ndarray, bool]:
    """Validate and copy a vector derivative returned by ``f(t, y)``.

    Requires exact shape ``(dim,)`` (no broadcasting). Returns ``(arr, is_finite)``.
    """
    if isinstance(
        raw, (bool, np.bool_, complex, np.complexfloating, np.timedelta64, np.datetime64)
    ):
        raise TypeError(
            f"Vector IVP derivative must be a 1D real vector, not {type(raw).__name__}."
        )
    if isinstance(raw, (int, float, numbers.Real, np.integer, np.floating)):
        raise NumerionValidationError(
            f"Vector IVP derivative must have shape ({dim},), got scalar {type(raw).__name__}."
        )
    if isinstance(raw, np.ndarray):
        _validate_ndarray_real_dtype(raw, "f(t, y)")
        if raw.ndim != 1 or raw.shape != (dim,):
            raise NumerionValidationError(
                f"Vector IVP derivative must have shape ({dim},), got {raw.shape}."
            )
        arr = _validate_1d_real_vector(raw, "f(t, y)", allow_nonfinite=True)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        if len(raw) != dim:
            raise NumerionValidationError(
                f"Vector IVP derivative must have shape ({dim},), got length {len(raw)}."
            )
        arr = _validate_1d_real_vector(raw, "f(t, y)", allow_nonfinite=True)
    else:
        raise TypeError(
            f"Vector IVP derivative must be a 1D real vector, got {type(raw).__name__}."
        )

    with np.errstate(all="ignore"):
        is_fin = bool(np.all(np.isfinite(arr)))
    return arr, is_fin


# ---------------------------------------------------------------------------
# Time-grid construction & midpoint validation
# ---------------------------------------------------------------------------


def _exceeds_relative_distortion(
    actual: float,
    reference: float,
    rtol: float = _GRID_DISTORTION_RTOL,
) -> bool:
    """Return True if ``actual`` deviates from ``reference`` beyond ``rtol``.

    Uses guarded relative ratio ``abs(actual - reference) / abs(reference)`` to
    avoid subnormal underflow/rounding of ``rtol * abs(reference)`` (NU-D023).
    """
    if not math.isfinite(actual) or not math.isfinite(reference) or reference == 0.0:
        return True
    if actual == 0.0 or (actual > 0.0) != (reference > 0.0):
        return True
    diff = abs(actual - reference)
    if not math.isfinite(diff):
        return True
    with np.errstate(all="ignore"):
        ratio = diff / abs(reference)
    return (not math.isfinite(ratio)) or (ratio > rtol)


def _build_time_grid(
    t0: float,
    t1: float,
    n_steps: int,
    *,
    requires_midpoint: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Construct and validate the fixed time grid, local steps, and optional midpoints.

    Returns ``(t_grid, dt, t_mid, h_nom)`` or raises :class:`NumerionNumericalError`
    if the grid collapses, reverses, overflows, or exceeds the 0.1% relative
    spacing/midpoint distortion limit.
    """
    forward = t1 > t0
    with np.errstate(all="ignore"):
        span = t1 - t0
        if math.isfinite(span):
            h_nom = span / n_steps
        else:
            h_nom = (t1 / n_steps) - (t0 / n_steps)

    if not math.isfinite(h_nom) or h_nom == 0.0:
        raise NumerionNumericalError(
            f"Nominal step size for t_span=({t0!r}, {t1!r}) and n_steps={n_steps} "
            "is non-finite or underflowed to zero."
        )
    if (forward and h_nom <= 0.0) or ((not forward) and h_nom >= 0.0):
        raise NumerionNumericalError(
            f"Nominal step size {h_nom!r} has wrong orientation for t_span=({t0!r}, {t1!r})."
        )

    # Symmetric indexed construction avoids overflow on large opposite-sign spans
    # such as (-1.5e308, 1.5e308) with n_steps >= 2.
    mid_idx = n_steps // 2
    idx_left = np.arange(mid_idx + 1, dtype=np.float64)
    idx_right = np.arange(n_steps - mid_idx - 1, 0, -1, dtype=np.float64)
    with np.errstate(all="ignore"):
        t_grid = np.empty(n_steps + 1, dtype=np.float64)
        t_grid[: mid_idx + 1] = t0 + idx_left * h_nom
        if idx_right.size > 0:
            t_grid[mid_idx + 1 : n_steps] = t1 - idx_right * h_nom
        t_grid[0] = t0
        t_grid[n_steps] = t1

        if not bool(np.all(np.isfinite(t_grid))):
            raise NumerionNumericalError("Constructed time grid contains non-finite values.")

        dt = np.diff(t_grid)
        if not bool(np.all(np.isfinite(dt))):
            raise NumerionNumericalError("Local time-grid step sizes overflowed float64.")

    # Strict monotonicity and orientation check
    if forward:
        if bool(np.any(dt <= 0.0)):
            raise NumerionNumericalError(
                "Time grid collapsed or failed strict ascending monotonicity in binary64."
            )
    else:
        if bool(np.any(dt >= 0.0)):
            raise NumerionNumericalError(
                "Time grid collapsed or failed strict descending monotonicity in binary64."
            )

    # 0.1% relative spacing distortion check (guarded ratio, no subnormal tolerance collapse)
    with np.errstate(all="ignore"):
        abs_h = abs(h_nom)
        rel_dev = np.abs(dt - h_nom) / abs_h
        max_dev = float(np.max(rel_dev))
    if not math.isfinite(max_dev) or max_dev > _GRID_DISTORTION_RTOL:
        raise NumerionNumericalError(
            f"Time grid spacing distortion ({max_dev:.3e}) exceeds operational "
            f"threshold {_GRID_DISTORTION_RTOL:.1e}."
        )

    # Also verify nominal span consistency when span is finite
    if math.isfinite(span) and _exceeds_relative_distortion(
        float(dt[0]) if n_steps == 1 else h_nom,
        span / n_steps,
    ):
        raise NumerionNumericalError("Nominal time-step deviates materially from interval span.")

    t_mid: np.ndarray | None = None
    if requires_midpoint:
        with np.errstate(all="ignore"):
            half_dt = 0.5 * dt
            t_mid = t_grid[:-1] + half_dt
            if not bool(np.all(np.isfinite(t_mid))):
                raise NumerionNumericalError("Midpoint stage times overflowed float64.")
            dt_left = t_mid - t_grid[:-1]
            dt_right = t_grid[1:] - t_mid

        # Require strictly interior midpoint coordinates
        if forward:
            interior_ok = bool(np.all((dt_left > 0.0) & (dt_right > 0.0)))
        else:
            interior_ok = bool(np.all((dt_left < 0.0) & (dt_right < 0.0)))
        if not interior_ok:
            raise NumerionNumericalError(
                "Midpoint stage time collapsed onto a step endpoint in binary64."
            )

        # Require midpoint offset distortion <= 0.1% relative to intended half-step:
        # |dt_left - dt/2| / |dt/2| == |dt_left - dt_right| / |dt|
        with np.errstate(all="ignore"):
            mid_dev = np.abs(dt_left - dt_right) / np.abs(dt)
            max_mid_dev = float(np.max(mid_dev))
        if not math.isfinite(max_mid_dev) or max_mid_dev > _GRID_DISTORTION_RTOL:
            raise NumerionNumericalError(
                f"Midpoint stage-time distortion ({max_mid_dev:.3e}) exceeds operational "
                f"threshold {_GRID_DISTORTION_RTOL:.1e}."
            )

    return t_grid, dt, t_mid, h_nom


# ---------------------------------------------------------------------------
# Guarded extreme-scale & boundary arithmetic helpers
# ---------------------------------------------------------------------------


def _is_exact_scaled_product(dt: float, k: float, denom: float, val: float) -> bool:
    """Return True iff ``(dt * k) / denom == val`` identically in binary64."""
    if val == 0.0:
        return dt == 0.0 or k == 0.0
    if (dt * k >= 0.0) != (val >= 0.0):
        # Use sign comparison via copysign to avoid overflow/underflow in dt * k
        pass
    sign_prod = (1 if dt > 0.0 else -1) * (1 if k > 0.0 else -1) * (1 if denom > 0.0 else -1)
    sign_val = 1 if val > 0.0 else -1
    if sign_prod != sign_val:
        return False

    m_dt, e_dt = math.frexp(abs(dt))
    m_k, e_k = math.frexp(abs(k))
    m_d, e_d = math.frexp(abs(denom))
    m_v, e_v = math.frexp(abs(val))

    sig_dt = int(math.ldexp(m_dt, 53))
    sig_k = int(math.ldexp(m_k, 53))
    sig_d = int(math.ldexp(m_d, 53))
    sig_v = int(math.ldexp(m_v, 53))

    # Compare (sig_dt * sig_k) * 2**(e_dt + e_k - 106) == (sig_v * sig_d) * 2**(e_v + e_d - 106)
    lhs = sig_dt * sig_k
    rhs = sig_v * sig_d
    diff_e = (e_dt + e_k) - (e_v + e_d)
    if diff_e >= 0:
        if diff_e > 120:
            return False
        return (lhs << diff_e) == rhs
    neg_diff = -diff_e
    if neg_diff > 120:
        return False
    return lhs == (rhs << neg_diff)


def _is_exact_linear_update(y: float, dt: float, denom: float, k: float, val: float) -> bool:
    """Return True iff ``y + (dt * k) / denom == val`` identically (used for |val| <= DBL_MIN)."""
    if y == 0.0:
        return _is_exact_scaled_product(dt, k, denom, val)
    if k == 0.0:
        return val == y

    # Express exact integer equation:
    # (val - y) * denom == dt * k
    # Since |val| <= DBL_MIN, if |y| is much larger than DBL_MIN, val - y might
    # still be exact only when exponents are within 120 bits.
    m_y, e_y = math.frexp(abs(y))
    m_v, e_v = math.frexp(abs(val)) if val != 0.0 else (0.0, 0)
    m_d, e_d = math.frexp(abs(denom))
    m_dt, e_dt = math.frexp(abs(dt))
    m_k, e_k = math.frexp(abs(k))

    sig_y = int(math.ldexp(m_y, 53)) * (1 if y > 0.0 else -1)
    sig_v = (int(math.ldexp(m_v, 53)) * (1 if val > 0.0 else -1)) if val != 0.0 else 0
    sig_d = int(math.ldexp(m_d, 53)) * (1 if denom > 0.0 else -1)
    sig_dt = int(math.ldexp(m_dt, 53)) * (1 if dt > 0.0 else -1)
    sig_k = int(math.ldexp(m_k, 53)) * (1 if k > 0.0 else -1)

    # Term 1: sig_v * sig_d * 2**(e_v + e_d - 106)
    # Term 2: -sig_y * sig_d * 2**(e_y + e_d - 106)
    # Term 3: -sig_dt * sig_k * 2**(e_dt + e_k - 106)
    exps = [e_y + e_d, e_dt + e_k]
    if val != 0.0:
        exps.append(e_v + e_d)
    e_min = min(exps)
    if max(exps) - e_min > 120:
        return False
    total = (
        ((sig_v * sig_d) << (e_v + e_d - e_min) if val != 0.0 else 0)
        - ((sig_y * sig_d) << (e_y + e_d - e_min))
        - ((sig_dt * sig_k) << (e_dt + e_k - e_min))
    )
    return total == 0


def _int_pow2_to_float(sig: int, exp: int) -> float:
    """Convert ``sig * 2**exp`` to float64 without intermediate integer-to-float overflow."""
    if sig == 0:
        return 0.0
    sign = -1.0 if sig < 0 else 1.0
    mag = -sig if sig < 0 else sig
    bl = mag.bit_length()
    if bl > 53:
        shift = bl - 53
        half = 1 << (shift - 1)
        rem_mask = (1 << shift) - 1
        rem = mag & rem_mask
        q = mag >> shift
        if rem > half or (rem == half and (q & 1) == 1):
            q += 1
        mag = q
        exp += shift
    try:
        return math.ldexp(sign * float(mag), exp)
    except OverflowError:
        return math.copysign(math.inf, sign)


def _exact_linear_cancellation_scalar(
    y: float,
    dt: float,
    denom: float,
    k: float,
    *,
    is_consumed: bool,
    context: str,
) -> float:
    """Resolve severe cancellation in ``y + (dt * k) / denom`` using exact significands."""
    # denom is always 1.0 or 2.0 in Euler/RK2/RK4 linear stage updates (exact power of 2).
    e_d_pow = 0 if denom == 1.0 else 1
    m_y, e_y = math.frexp(abs(y))
    m_dt, e_dt = math.frexp(abs(dt))
    m_k, e_k = math.frexp(abs(k))

    sig_y = int(math.ldexp(m_y, 53)) * (1 if y > 0.0 else -1)
    sig_dt = int(math.ldexp(m_dt, 53)) * (1 if dt > 0.0 else -1)
    sig_k = int(math.ldexp(m_k, 53)) * (1 if k > 0.0 else -1)

    ey_act = e_y - 53
    ep_act = e_dt + e_k - 106 - e_d_pow
    e_min = ey_act if ey_act <= ep_act else ep_act
    if (ey_act - e_min) > 160 or (ep_act - e_min) > 160:
        if is_consumed:
            raise NumerionNumericalError(
                f"{context} encountered unsupported extreme-scale cancellation."
            )
        return 0.0

    exact_num = (sig_y << (ey_act - e_min)) + ((sig_dt * sig_k) << (ep_act - e_min))
    if exact_num == 0:
        return 0.0

    val = _int_pow2_to_float(exact_num, e_min)
    if not math.isfinite(val):
        return val
    if is_consumed and abs(val) <= _DBL_MIN:
        if val == 0.0:
            raise NumerionNumericalError(
                f"{context} underflowed from a nonzero cancellation remainder to 0.0."
            )
        if not _is_exact_linear_update(y, dt, denom, k, val):
            raise NumerionNumericalError(
                f"{context} cancellation remainder rounded inexactly at or below "
                "the binary64 normal/subnormal boundary."
            )
    return val


def _balanced_linear_update_scalar(
    y: float,
    dt: float,
    denom: float,
    k: float,
    *,
    is_consumed: bool,
    context: str,
) -> float:
    """Compute ``y + (dt * k) / denom`` in binary exponent space with boundary guards."""
    if k == 0.0:
        return y

    m_dt, e_dt = math.frexp(dt)
    m_k, e_k = math.frexp(k)
    m_d, e_d = math.frexp(denom)
    m_inc = (m_dt * m_k) / m_d
    e_inc = e_dt + e_k - e_d
    m_inc, e_extra = math.frexp(m_inc)
    e_inc += e_extra

    if y == 0.0:
        s_val = m_inc
        e_max = e_inc
    else:
        m_y, e_y = math.frexp(y)
        e_max = e_y if e_y >= e_inc else e_inc
        s_val = math.ldexp(m_y, e_y - e_max) + math.ldexp(m_inc, e_inc - e_max)
        if denom in (1.0, 2.0) and abs(s_val) <= 2.0**-40:
            return _exact_linear_cancellation_scalar(
                y, dt, denom, k, is_consumed=is_consumed, context=context
            )

    if s_val == 0.0:
        return 0.0

    try:
        val = math.ldexp(s_val, e_max)
    except OverflowError:
        return math.copysign(math.inf, s_val)

    if not math.isfinite(val):
        return val

    if is_consumed and abs(val) <= _DBL_MIN:
        if val == 0.0:
            raise NumerionNumericalError(
                f"{context} underflowed from a nonzero value to 0.0 in binary64 storage."
            )
        if not _is_exact_linear_update(y, dt, denom, k, val):
            raise NumerionNumericalError(
                f"{context} rounded inexactly at or below the binary64 normal/subnormal boundary."
            )
    return val


def _sum_scaled_terms(terms: list[tuple[float, int]]) -> tuple[float, int]:
    """Sum ``(mantissa, exponent)`` pairs with common-exponent scaling and ``math.fsum``."""
    remaining = [(m, e) for m, e in terms if m != 0.0]
    while remaining:
        e_max = max(e for _, e in remaining)
        active: list[float] = []
        deferred: list[tuple[float, int]] = []
        for m, e in remaining:
            if e >= e_max - 100:
                active.append(math.ldexp(m, e - e_max))
            else:
                deferred.append((m, e))
        total = math.fsum(active)
        if total != 0.0:
            if deferred:
                m_tot, e_tot = math.frexp(total)
                e_tot_abs = e_max + e_tot
                max_def_e = max(e for _, e in deferred)
                if max_def_e >= e_tot_abs - 55:
                    remaining = [(m_tot, e_tot_abs), *deferred]
                    continue
            return total, e_max
        remaining = deferred
    return 0.0, 0


def _balanced_rk4_update_scalar(
    y: float,
    dt: float,
    k1: float,
    k2: float,
    k3: float,
    k4: float,
    *,
    is_consumed: bool,
    context: str,
) -> float:
    """Compute ``y + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)`` in binary exponent space."""
    terms: list[tuple[float, int]] = []
    if k1 != 0.0:
        terms.append(math.frexp(k1))
    if k2 != 0.0:
        m2, e2 = math.frexp(k2)
        terms.append((m2, e2 + 1))
    if k3 != 0.0:
        m3, e3 = math.frexp(k3)
        terms.append((m3, e3 + 1))
    if k4 != 0.0:
        terms.append(math.frexp(k4))

    w_val, e_wbase = _sum_scaled_terms(terms)
    if w_val == 0.0:
        return y

    m_w, e_w_extra = math.frexp(w_val)
    e_w = e_wbase + e_w_extra
    m_dt, e_dt = math.frexp(dt)
    m_6, e_6 = math.frexp(6.0)

    m_inc = (m_dt * m_w) / m_6
    e_inc = e_dt + e_w - e_6
    m_inc, e_extra = math.frexp(m_inc)
    e_inc += e_extra

    if y == 0.0:
        s_val = m_inc
        e_max = e_inc
    else:
        m_y, e_y = math.frexp(y)
        e_max = e_y if e_y >= e_inc else e_inc
        s_val = math.ldexp(m_y, e_y - e_max) + math.ldexp(m_inc, e_inc - e_max)

    if y != 0.0 and abs(s_val) <= 2.0**-40:
        val_chk = _exact_rk4_boundary_resolve(
            y, dt, k1, k2, k3, k4, is_consumed=is_consumed, context=context
        )
        if val_chk is not None:
            return val_chk
        raise NumerionNumericalError(
            f"{context} encountered unsupported wide-exponent RK4 cancellation."
        )

    if s_val == 0.0:
        if is_consumed and not _is_exact_rk4_update(y, dt, k1, k2, k3, k4, 0.0):
            raise NumerionNumericalError(
                f"{context} underflowed or rounded inexactly to 0.0 at or below "
                "the binary64 normal/subnormal boundary."
            )
        return 0.0

    try:
        val = math.ldexp(s_val, e_max)
    except OverflowError:
        return math.copysign(math.inf, s_val)

    if not math.isfinite(val):
        return val

    if is_consumed and abs(val) <= _DBL_MIN:
        if val == 0.0:
            raise NumerionNumericalError(
                f"{context} underflowed from a nonzero value to 0.0 in binary64 storage."
            )
        if not _is_exact_rk4_update(y, dt, k1, k2, k3, k4, val):
            raise NumerionNumericalError(
                f"{context} rounded inexactly at or below the binary64 normal/subnormal boundary."
            )
    return val


def _exact_rk4_terms(
    y: float, dt: float, k1: float, k2: float, k3: float, k4: float
) -> tuple[int, int] | None:
    """Return exact ``(num, e_min)`` for ``6*y + dt*(k1 + 2*k2 + 2*k3 + k4)`` if bounded."""
    m_dt, e_dt = math.frexp(abs(dt))
    sig_dt = int(math.ldexp(m_dt, 53)) * (1 if dt > 0.0 else -1)
    edt_act = e_dt - 53

    # Build exact (sig, exp) terms for 6*y + dt*(k1 + 2*k2 + 2*k3 + k4)
    raw_terms: list[tuple[int, int]] = []
    if y != 0.0:
        my, ey = math.frexp(abs(y))
        raw_terms.append((6 * int(math.ldexp(my, 53)) * (1 if y > 0.0 else -1), ey - 53))
    for coeff, kv in ((1, k1), (2, k2), (2, k3), (1, k4)):
        if kv != 0.0:
            mk, ek = math.frexp(abs(kv))
            sk = int(math.ldexp(mk, 53)) * (1 if kv > 0.0 else -1)
            raw_terms.append((coeff * sig_dt * sk, edt_act + ek - 53))
    if not raw_terms:
        return 0, 0
    exps = [e for _, e in raw_terms]
    e_min = min(exps)
    if max(exps) - e_min > 200:
        return None
    total = sum(s << (e - e_min) for s, e in raw_terms)
    return total, e_min


def _is_exact_rk4_update(
    y: float, dt: float, k1: float, k2: float, k3: float, k4: float, val: float
) -> bool:
    """Return True iff ``y + (dt/6)*(k1 + 2*k2 + 2*k3 + k4) == val`` identically."""
    exact = _exact_rk4_terms(y, dt, k1, k2, k3, k4)
    if exact is None:
        return False
    num, e_min = exact
    if val == 0.0:
        return num == 0
    if num == 0:
        return False
    mv, ev = math.frexp(abs(val))
    sv = 6 * int(math.ldexp(mv, 53)) * (1 if val > 0.0 else -1)
    ev_act = ev - 53
    if ev_act >= e_min:
        if ev_act - e_min > 200:
            return False
        return (sv << (ev_act - e_min)) == num
    if e_min - ev_act > 200:
        return False
    return sv == (num << (e_min - ev_act))


def _exact_rk4_boundary_resolve(
    y: float,
    dt: float,
    k1: float,
    k2: float,
    k3: float,
    k4: float,
    *,
    is_consumed: bool,
    context: str,
) -> float | None:
    """Resolve severe cancellation in RK4 update from original validated operands."""
    exact = _exact_rk4_terms(y, dt, k1, k2, k3, k4)
    if exact is None:
        return None
    num, e_min = exact
    if num == 0:
        return 0.0
    # Approximate num / 6 * 2**e_min safely in float64
    q_int = num // 6 if num >= 0 else -((-num) // 6)
    rem = num - 6 * q_int
    val_q = _int_pow2_to_float(q_int, e_min)
    val_r = _int_pow2_to_float(rem, e_min) / 6.0 if rem != 0 else 0.0
    val = val_q + val_r
    if not math.isfinite(val):
        return val
    if is_consumed and abs(val) <= _DBL_MIN:
        if val == 0.0 or not _is_exact_rk4_update(y, dt, k1, k2, k3, k4, val):
            raise NumerionNumericalError(
                f"{context} cancellation remainder is nonzero and unrepresentable "
                "at or below the binary64 normal/subnormal boundary."
            )
    return val


def _is_exact_linear_update_exp(
    y: float,
    dt: float,
    denom: float,
    m_w: float,
    e_w: int,
    val: float,
) -> bool:
    """Return True iff ``y + (dt * (m_w * 2**e_w)) / denom == val`` identically."""
    if y == 0.0:
        return _is_exact_scaled_product_exp(dt, m_w, e_w, denom, val)
    if m_w == 0.0:
        return val == y
    m_y, e_y = math.frexp(abs(y))
    m_v, e_v = math.frexp(abs(val)) if val != 0.0 else (0.0, 0)
    m_d, e_d = math.frexp(abs(denom))
    m_dt, e_dt = math.frexp(abs(dt))

    sig_y = int(math.ldexp(m_y, 53)) * (1 if y > 0.0 else -1)
    sig_v = (int(math.ldexp(m_v, 53)) * (1 if val > 0.0 else -1)) if val != 0.0 else 0
    sig_d = int(math.ldexp(m_d, 53)) * (1 if denom > 0.0 else -1)
    sig_dt = int(math.ldexp(m_dt, 53)) * (1 if dt > 0.0 else -1)
    sig_w = int(math.ldexp(abs(m_w), 53)) * (1 if m_w > 0.0 else -1)

    exps = [e_y + e_d, e_dt + e_w]
    if val != 0.0:
        exps.append(e_v + e_d)
    e_min = min(exps)
    if max(exps) - e_min > 120:
        return False
    total = (
        ((sig_v * sig_d) << (e_v + e_d - e_min) if val != 0.0 else 0)
        - ((sig_y * sig_d) << (e_y + e_d - e_min))
        - ((sig_dt * sig_w) << (e_dt + e_w - e_min))
    )
    return total == 0


def _is_exact_scaled_product_exp(
    dt: float,
    m_w: float,
    e_w: int,
    denom: float,
    val: float,
) -> bool:
    """Return True iff ``(dt * (m_w * 2**e_w)) / denom == val`` identically."""
    if val == 0.0:
        return m_w == 0.0 or dt == 0.0
    sign_prod = (1 if dt > 0.0 else -1) * (1 if m_w > 0.0 else -1) * (1 if denom > 0.0 else -1)
    if sign_prod != (1 if val > 0.0 else -1):
        return False
    m_dt, e_dt = math.frexp(abs(dt))
    m_d, e_d = math.frexp(abs(denom))
    m_v, e_v = math.frexp(abs(val))
    sig_dt = int(math.ldexp(m_dt, 53))
    sig_w = int(math.ldexp(abs(m_w), 53))
    sig_d = int(math.ldexp(m_d, 53))
    sig_v = int(math.ldexp(m_v, 53))
    lhs = sig_dt * sig_w
    rhs = sig_v * sig_d
    diff_e = (e_dt + e_w) - (e_v + e_d)
    if diff_e >= 0:
        if diff_e > 120:
            return False
        return (lhs << diff_e) == rhs
    neg_diff = -diff_e
    if neg_diff > 120:
        return False
    return lhs == (rhs << neg_diff)


def _is_scalar_extreme(x: float) -> bool:
    ax = abs(x)
    return ax > 0.0 and (ax < _SAFE_MIN or ax > _SAFE_MAX)


def _is_array_extreme(arr: np.ndarray) -> bool:
    with np.errstate(all="ignore"):
        a = np.abs(arr)
        nz = a > 0.0
        if not bool(np.any(nz)):
            return False
        return bool(np.any((a < _SAFE_MIN) & nz) or np.any(a > _SAFE_MAX))


def _linear_update_scalar(
    y: float,
    dt: float,
    denom: float,
    k: float,
    *,
    is_consumed: bool,
    context: str,
) -> float:
    """Fast-path scalar ``y + (dt / denom) * k`` with automatic balanced fallback."""
    if k == 0.0:
        return y
    use_bal = _is_scalar_extreme(dt) or _is_scalar_extreme(k) or _is_scalar_extreme(y)
    if not use_bal:
        with np.errstate(all="ignore"):
            inc = (dt * k) / denom
            val = y + inc
        if not math.isfinite(inc) or not math.isfinite(val):
            use_bal = True
        elif y != 0.0 and inc != 0.0 and abs(val) <= 2.0**-40 * max(abs(y), abs(inc)):
            use_bal = True
        elif is_consumed:
            if abs(inc) <= _DBL_MIN or abs(val) <= _DBL_MIN:
                use_bal = True
    if use_bal:
        return _balanced_linear_update_scalar(
            y, dt, denom, k, is_consumed=is_consumed, context=context
        )
    return val


def _linear_update_vector(
    y: np.ndarray,
    dt: float,
    denom: float,
    k: np.ndarray,
    *,
    is_consumed: bool,
    context: str,
) -> np.ndarray:
    """Fast-path vector ``y + (dt / denom) * k`` with automatic per-element fallback."""
    use_bal = _is_scalar_extreme(dt) or _is_array_extreme(k) or _is_array_extreme(y)
    if not use_bal:
        with np.errstate(all="ignore"):
            inc = (dt * k) / denom
            val = y + inc
            ok = bool(np.all(np.isfinite(inc)) and np.all(np.isfinite(val)))
            if ok:
                cancel_y = (
                    (y != 0.0)
                    & (inc != 0.0)
                    & (np.abs(val) <= 2.0**-40 * np.maximum(np.abs(y), np.abs(inc)))
                )
                if bool(np.any(cancel_y)):
                    ok = False
            if ok and is_consumed:
                nz_k = k != 0.0
                if bool(np.any(nz_k & ((np.abs(inc) <= _DBL_MIN) | (np.abs(val) <= _DBL_MIN)))):
                    ok = False
        if ok:
            return val
    out = np.empty_like(y, dtype=np.float64)
    for j in range(y.shape[0]):
        out[j] = _balanced_linear_update_scalar(
            float(y[j]),
            dt,
            denom,
            float(k[j]),
            is_consumed=is_consumed,
            context=f"{context}[{j}]",
        )
    return out


def _rk4_update_scalar(
    y: float,
    dt: float,
    k1: float,
    k2: float,
    k3: float,
    k4: float,
    *,
    is_consumed: bool,
    context: str,
) -> float:
    """Fast-path scalar RK4 update with automatic balanced fallback."""
    use_bal = (
        _is_scalar_extreme(dt)
        or _is_scalar_extreme(y)
        or _is_scalar_extreme(k1)
        or _is_scalar_extreme(k2)
        or _is_scalar_extreme(k3)
        or _is_scalar_extreme(k4)
    )
    if not use_bal:
        with np.errstate(all="ignore"):
            wsum = math.fsum((k1, 2.0 * k2, 2.0 * k3, k4))
            inc = (dt * wsum) / 6.0
            val = y + inc
        if not (math.isfinite(wsum) and math.isfinite(inc) and math.isfinite(val)):
            use_bal = True
        elif y != 0.0 and inc != 0.0 and abs(val) <= 2.0**-40 * max(abs(y), abs(inc)):
            use_bal = True
        elif is_consumed:
            any_nz = (k1 != 0.0) or (k2 != 0.0) or (k3 != 0.0) or (k4 != 0.0)
            if any_nz and (abs(inc) <= _DBL_MIN or abs(val) <= _DBL_MIN):
                use_bal = True
    if use_bal:
        return _balanced_rk4_update_scalar(
            y, dt, k1, k2, k3, k4, is_consumed=is_consumed, context=context
        )
    return val


def _rk4_update_vector(
    y: np.ndarray,
    dt: float,
    k1: np.ndarray,
    k2: np.ndarray,
    k3: np.ndarray,
    k4: np.ndarray,
    *,
    is_consumed: bool,
    context: str,
) -> np.ndarray:
    """Fast-path vector RK4 update with automatic per-element balanced fallback."""
    use_bal = (
        _is_scalar_extreme(dt)
        or _is_array_extreme(y)
        or _is_array_extreme(k1)
        or _is_array_extreme(k2)
        or _is_array_extreme(k3)
        or _is_array_extreme(k4)
    )
    if not use_bal:
        with np.errstate(all="ignore"):
            wsum = k1 + 2.0 * k2 + 2.0 * k3 + k4
            w_scale = np.abs(k1) + 2.0 * np.abs(k2) + 2.0 * np.abs(k3) + np.abs(k4)
            inc = (dt * wsum) / 6.0
            val = y + inc
            ok = bool(
                np.all(np.isfinite(wsum))
                and np.all(np.isfinite(w_scale))
                and np.all(np.isfinite(inc))
                and np.all(np.isfinite(val))
            )
            if ok:
                cancel_w = (w_scale > 0.0) & (np.abs(wsum) <= 1e-12 * w_scale)
                cancel_y = (
                    (y != 0.0)
                    & (inc != 0.0)
                    & (np.abs(val) <= 2.0**-40 * np.maximum(np.abs(y), np.abs(inc)))
                )
                if bool(np.any(cancel_w | cancel_y)):
                    ok = False
            if ok and is_consumed:
                any_nz = (k1 != 0.0) | (k2 != 0.0) | (k3 != 0.0) | (k4 != 0.0)
                if bool(np.any(any_nz & ((np.abs(inc) <= _DBL_MIN) | (np.abs(val) <= _DBL_MIN)))):
                    ok = False
        if ok:
            return val
    out = np.empty_like(y, dtype=np.float64)
    for j in range(y.shape[0]):
        out[j] = _balanced_rk4_update_scalar(
            float(y[j]),
            dt,
            float(k1[j]),
            float(k2[j]),
            float(k3[j]),
            float(k4[j]),
            is_consumed=is_consumed,
            context=f"{context}[{j}]",
        )
    return out


# ---------------------------------------------------------------------------
# Callback invocation & prefix packaging helpers
# ---------------------------------------------------------------------------


def _eval_scalar(f: Callable[..., Any], t_val: float, y_val: float) -> tuple[float, bool]:
    """Invoke scalar callback outside internal errstate and validate derivative."""
    raw = f(float(t_val), float(y_val))
    return _validate_derivative_scalar(raw)


def _eval_vector(
    f: Callable[..., Any],
    t_val: float,
    y_vec: np.ndarray,
    dim: int,
) -> tuple[np.ndarray, bool]:
    """Invoke vector callback with an isolated read-only snapshot and copy derivative."""
    snap = y_vec.copy()
    snap.flags.writeable = False
    raw = f(float(t_val), snap)
    return _validate_derivative_vector(raw, dim)


def _state_is_finite(state: float | np.ndarray, is_scalar: bool) -> bool:
    if is_scalar:
        return math.isfinite(state)  # type: ignore[arg-type]
    with np.errstate(all="ignore"):
        return bool(np.all(np.isfinite(state)))


def _make_prefix_result(
    t_grid: np.ndarray,
    y_hist: np.ndarray,
    steps_taken: int,
    n_evals: int,
    h_nom: float,
    reason: ODETerminationReason,
) -> ODEResult:
    """Return a freshly copied, owned read-only valid-prefix failure result."""
    t_prefix = make_readonly(t_grid[: steps_taken + 1].copy())
    y_prefix = make_readonly(y_hist[: steps_taken + 1].copy())
    return ODEResult(
        t=t_prefix,
        y=y_prefix,
        success=False,
        steps_taken=steps_taken,
        function_evaluations=n_evals,
        step_size=float(h_nom),
        termination_reason=reason,
    )


def _validate_and_prepare(
    f: Any,
    t_span: Any,
    y0: Any,
    n_steps: Any,
    max_steps: Any,
    max_trajectory_elements: Any,
    *,
    requires_midpoint: bool,
) -> tuple[
    ODEResult | None,
    bool,
    int,
    float | np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    float,
]:
    """Validate inputs, enforce guards, handle zero-length spans, and build the time grid."""
    if not callable(f):
        raise TypeError(f"f must be callable, got {type(f).__name__}.")

    t0, t1 = _validate_t_span(t_span)
    is_scalar, dim, y0_val = _validate_initial_state(y0)
    n_req = _validate_positive_int(n_steps, "n_steps")
    max_s = _validate_positive_int(max_steps, "max_steps")
    max_elem = _validate_positive_int(max_trajectory_elements, "max_trajectory_elements")

    if n_req > max_s:
        raise NumerionValidationError(f"n_steps ({n_req}) exceeds configured max_steps ({max_s}).")

    # Arbitrary-precision Python integer arithmetic prevents integer overflow.
    total_elements = (n_req + 1) * (dim + 1)
    if total_elements > max_elem:
        raise NumerionValidationError(
            f"Requested trajectory elements ({total_elements}) for n_steps={n_req} "
            f"and dim={dim} exceeds max_trajectory_elements ({max_elem})."
        )

    # Binding D-05: Zero-length interval succeeds after full validation without calling f.
    if t0 == t1:
        t_arr = make_readonly(np.array([t0], dtype=np.float64))
        if is_scalar:
            y_arr = make_readonly(np.array([y0_val], dtype=np.float64))
        else:
            y_arr = make_readonly(np.asarray(y0_val, dtype=np.float64).reshape(1, dim).copy())
        zero_res = ODEResult(
            t=t_arr,
            y=y_arr,
            success=True,
            steps_taken=0,
            function_evaluations=0,
            step_size=0.0,
            termination_reason=ODETerminationReason.ZERO_LENGTH_INTERVAL,
        )
        return zero_res, is_scalar, dim, y0_val, None, None, None, 0.0

    t_grid, dt, t_mid, h_nom = _build_time_grid(t0, t1, n_req, requires_midpoint=requires_midpoint)
    return None, is_scalar, dim, y0_val, t_grid, dt, t_mid, h_nom


# ---------------------------------------------------------------------------
# Public explicit fixed-step ODE solvers
# ---------------------------------------------------------------------------


def euler(
    f: Callable[[float, Any], Any],
    t_span: Any,
    y0: Any,
    n_steps: int,
    *,
    max_steps: int = 1_000_000,
    max_trajectory_elements: int = 10_000_000,
) -> ODEResult:
    """Integrate ``dy/dt = f(t, y)`` using the explicit forward Euler method.

    Recurrence on fixed time grid ``t[0..N]`` with signed local steps
    ``dt_i = t[i + 1] - t[i]``::

        k1 = f(t_i, y_i)
        y_{i+1} = y_i + dt_i * k1

    Performs exactly 1 derivative evaluation per completed step.
    """
    zero_res, is_scalar, dim, y0_val, t_grid, dt, _, h_nom = _validate_and_prepare(
        f,
        t_span,
        y0,
        n_steps,
        max_steps,
        max_trajectory_elements,
        requires_midpoint=False,
    )
    if zero_res is not None:
        return zero_res
    assert t_grid is not None and dt is not None

    n_req = dt.shape[0]
    n_evals = 0

    if is_scalar:
        y_hist = np.empty(n_req + 1, dtype=np.float64)
        y_curr: float = float(y0_val)  # type: ignore[arg-type]
        y_hist[0] = y_curr

        for i in range(n_req):
            dt_i = float(dt[i])
            k1, ok = _eval_scalar(f, float(t_grid[i]), y_curr)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y_next = _linear_update_scalar(
                y_curr,
                dt_i,
                1.0,
                k1,
                is_consumed=(i + 1 < n_req),
                context=f"Euler step {i} state update",
            )
            if not math.isfinite(y_next):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )
            y_curr = y_next
            y_hist[i + 1] = y_curr
    else:
        y_hist = np.empty((n_req + 1, dim), dtype=np.float64)
        y_curr_vec = np.array(y0_val, dtype=np.float64, copy=True)
        y_hist[0] = y_curr_vec

        for i in range(n_req):
            dt_i = float(dt[i])
            k1_vec, ok = _eval_vector(f, float(t_grid[i]), y_curr_vec, dim)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y_next_vec = _linear_update_vector(
                y_curr_vec,
                dt_i,
                1.0,
                k1_vec,
                is_consumed=(i + 1 < n_req),
                context=f"Euler step {i} state update",
            )
            if not _state_is_finite(y_next_vec, False):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )
            y_curr_vec = y_next_vec
            y_hist[i + 1] = y_curr_vec

    return ODEResult(
        t=make_readonly(t_grid),
        y=make_readonly(y_hist),
        success=True,
        steps_taken=n_req,
        function_evaluations=n_evals,
        step_size=float(h_nom),
        termination_reason=ODETerminationReason.COMPLETED,
    )


def rk2(
    f: Callable[[float, Any], Any],
    t_span: Any,
    y0: Any,
    n_steps: int,
    *,
    max_steps: int = 1_000_000,
    max_trajectory_elements: int = 10_000_000,
) -> ODEResult:
    """Integrate ``dy/dt = f(t, y)`` using the explicit midpoint RK2 method.

    Recurrence on fixed time grid ``t[0..N]`` with signed local steps
    ``dt_i = t[i + 1] - t[i]`` and validated interior midpoints ``t_mid[i]``::

        k1 = f(t_i, y_i)
        y_mid = y_i + (dt_i / 2) * k1
        k2 = f(t_mid, y_mid)
        y_{i+1} = y_i + dt_i * k2

    Performs exactly 2 derivative evaluations per completed step.
    """
    zero_res, is_scalar, dim, y0_val, t_grid, dt, t_mid, h_nom = _validate_and_prepare(
        f,
        t_span,
        y0,
        n_steps,
        max_steps,
        max_trajectory_elements,
        requires_midpoint=True,
    )
    if zero_res is not None:
        return zero_res
    assert t_grid is not None and dt is not None and t_mid is not None

    n_req = dt.shape[0]
    n_evals = 0

    if is_scalar:
        y_hist = np.empty(n_req + 1, dtype=np.float64)
        y_curr: float = float(y0_val)  # type: ignore[arg-type]
        y_hist[0] = y_curr

        for i in range(n_req):
            dt_i = float(dt[i])
            t_i = float(t_grid[i])
            tm_i = float(t_mid[i])

            k1, ok = _eval_scalar(f, t_i, y_curr)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y_mid = _linear_update_scalar(
                y_curr,
                dt_i,
                2.0,
                k1,
                is_consumed=True,
                context=f"RK2 step {i} midpoint stage state",
            )
            if not math.isfinite(y_mid):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )

            k2, ok = _eval_scalar(f, tm_i, y_mid)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y_next = _linear_update_scalar(
                y_curr,
                dt_i,
                1.0,
                k2,
                is_consumed=(i + 1 < n_req),
                context=f"RK2 step {i} final state update",
            )
            if not math.isfinite(y_next):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )
            y_curr = y_next
            y_hist[i + 1] = y_curr
    else:
        y_hist = np.empty((n_req + 1, dim), dtype=np.float64)
        y_curr_vec = np.array(y0_val, dtype=np.float64, copy=True)
        y_hist[0] = y_curr_vec

        for i in range(n_req):
            dt_i = float(dt[i])
            t_i = float(t_grid[i])
            tm_i = float(t_mid[i])

            k1_vec, ok = _eval_vector(f, t_i, y_curr_vec, dim)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y_mid_vec = _linear_update_vector(
                y_curr_vec,
                dt_i,
                2.0,
                k1_vec,
                is_consumed=True,
                context=f"RK2 step {i} midpoint stage state",
            )
            if not _state_is_finite(y_mid_vec, False):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )

            k2_vec, ok = _eval_vector(f, tm_i, y_mid_vec, dim)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y_next_vec = _linear_update_vector(
                y_curr_vec,
                dt_i,
                1.0,
                k2_vec,
                is_consumed=(i + 1 < n_req),
                context=f"RK2 step {i} final state update",
            )
            if not _state_is_finite(y_next_vec, False):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )
            y_curr_vec = y_next_vec
            y_hist[i + 1] = y_curr_vec

    return ODEResult(
        t=make_readonly(t_grid),
        y=make_readonly(y_hist),
        success=True,
        steps_taken=n_req,
        function_evaluations=n_evals,
        step_size=float(h_nom),
        termination_reason=ODETerminationReason.COMPLETED,
    )


def rk4(
    f: Callable[[float, Any], Any],
    t_span: Any,
    y0: Any,
    n_steps: int,
    *,
    max_steps: int = 1_000_000,
    max_trajectory_elements: int = 10_000_000,
) -> ODEResult:
    """Integrate ``dy/dt = f(t, y)`` using the classical four-stage RK4 method.

    Recurrence on fixed time grid ``t[0..N]`` with signed local steps
    ``dt_i = t[i + 1] - t[i]`` and validated interior midpoints ``t_mid[i]``::

        k1 = f(t_i, y_i)
        k2 = f(t_mid, y_i + (dt_i / 2) * k1)
        k3 = f(t_mid, y_i + (dt_i / 2) * k2)
        k4 = f(t_{i+1}, y_i + dt_i * k3)
        y_{i+1} = y_i + (dt_i / 6) * (k1 + 2*k2 + 2*k3 + k4)

    Performs exactly 4 derivative evaluations per completed step.
    """
    zero_res, is_scalar, dim, y0_val, t_grid, dt, t_mid, h_nom = _validate_and_prepare(
        f,
        t_span,
        y0,
        n_steps,
        max_steps,
        max_trajectory_elements,
        requires_midpoint=True,
    )
    if zero_res is not None:
        return zero_res
    assert t_grid is not None and dt is not None and t_mid is not None

    n_req = dt.shape[0]
    n_evals = 0

    if is_scalar:
        y_hist = np.empty(n_req + 1, dtype=np.float64)
        y_curr: float = float(y0_val)  # type: ignore[arg-type]
        y_hist[0] = y_curr

        for i in range(n_req):
            dt_i = float(dt[i])
            t_i = float(t_grid[i])
            tm_i = float(t_mid[i])
            t_next = float(t_grid[i + 1])

            k1, ok = _eval_scalar(f, t_i, y_curr)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y2 = _linear_update_scalar(
                y_curr,
                dt_i,
                2.0,
                k1,
                is_consumed=True,
                context=f"RK4 step {i} stage-2 state",
            )
            if not math.isfinite(y2):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )

            k2, ok = _eval_scalar(f, tm_i, y2)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y3 = _linear_update_scalar(
                y_curr,
                dt_i,
                2.0,
                k2,
                is_consumed=True,
                context=f"RK4 step {i} stage-3 state",
            )
            if not math.isfinite(y3):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )

            k3, ok = _eval_scalar(f, tm_i, y3)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y4 = _linear_update_scalar(
                y_curr,
                dt_i,
                1.0,
                k3,
                is_consumed=True,
                context=f"RK4 step {i} stage-4 state",
            )
            if not math.isfinite(y4):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )

            k4, ok = _eval_scalar(f, t_next, y4)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y_next = _rk4_update_scalar(
                y_curr,
                dt_i,
                k1,
                k2,
                k3,
                k4,
                is_consumed=(i + 1 < n_req),
                context=f"RK4 step {i} final state update",
            )
            if not math.isfinite(y_next):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )
            y_curr = y_next
            y_hist[i + 1] = y_curr
    else:
        y_hist = np.empty((n_req + 1, dim), dtype=np.float64)
        y_curr_vec = np.array(y0_val, dtype=np.float64, copy=True)
        y_hist[0] = y_curr_vec

        for i in range(n_req):
            dt_i = float(dt[i])
            t_i = float(t_grid[i])
            tm_i = float(t_mid[i])
            t_next = float(t_grid[i + 1])

            k1_vec, ok = _eval_vector(f, t_i, y_curr_vec, dim)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y2_vec = _linear_update_vector(
                y_curr_vec,
                dt_i,
                2.0,
                k1_vec,
                is_consumed=True,
                context=f"RK4 step {i} stage-2 state",
            )
            if not _state_is_finite(y2_vec, False):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )

            k2_vec, ok = _eval_vector(f, tm_i, y2_vec, dim)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y3_vec = _linear_update_vector(
                y_curr_vec,
                dt_i,
                2.0,
                k2_vec,
                is_consumed=True,
                context=f"RK4 step {i} stage-3 state",
            )
            if not _state_is_finite(y3_vec, False):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )

            k3_vec, ok = _eval_vector(f, tm_i, y3_vec, dim)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y4_vec = _linear_update_vector(
                y_curr_vec,
                dt_i,
                1.0,
                k3_vec,
                is_consumed=True,
                context=f"RK4 step {i} stage-4 state",
            )
            if not _state_is_finite(y4_vec, False):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )

            k4_vec, ok = _eval_vector(f, t_next, y4_vec, dim)
            n_evals += 1
            if not ok:
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_DERIVATIVE
                )

            y_next_vec = _rk4_update_vector(
                y_curr_vec,
                dt_i,
                k1_vec,
                k2_vec,
                k3_vec,
                k4_vec,
                is_consumed=(i + 1 < n_req),
                context=f"RK4 step {i} final state update",
            )
            if not _state_is_finite(y_next_vec, False):
                return _make_prefix_result(
                    t_grid, y_hist, i, n_evals, h_nom, ODETerminationReason.NON_FINITE_STATE
                )
            y_curr_vec = y_next_vec
            y_hist[i + 1] = y_curr_vec

    return ODEResult(
        t=make_readonly(t_grid),
        y=make_readonly(y_hist),
        success=True,
        steps_taken=n_req,
        function_evaluations=n_evals,
        step_size=float(h_nom),
        termination_reason=ODETerminationReason.COMPLETED,
    )
