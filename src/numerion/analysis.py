"""Scalar and matrix numerical error and convergence analysis utilities (M01 + M02).

Provides:
- :func:`absolute_error` (M01)
- :func:`relative_error` (M01)
- :func:`estimate_convergence_order` (M01)
- :func:`residual` (M02)
- :func:`normalized_backward_error` (M02)
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from numerion._array_validation import validate_real_array
from numerion._validation import validate_finite_float
from numerion.exceptions import NumerionNumericalError, NumerionValidationError

__all__ = [
    "absolute_error",
    "relative_error",
    "estimate_convergence_order",
    "residual",
    "normalized_backward_error",
]


def absolute_error(approx: float, reference: float) -> float:
    """Return ``|approx - reference|`` for finite real scalars."""
    approx_f = validate_finite_float(approx, "approx")
    ref_f = validate_finite_float(reference, "reference")
    diff = abs(approx_f - ref_f)
    if not math.isfinite(diff):
        raise NumerionNumericalError(
            f"Absolute error overflowed float64 for approx={approx_f!r}, reference={ref_f!r}."
        )
    return diff


def relative_error(approx: float, reference: float) -> float:
    """Return ``|approx - reference| / |reference|`` for finite real scalars.

    Policy:
    - ``relative_error(0.0, 0.0)`` returns ``0.0``.
    - ``relative_error(nonzero, 0.0)`` raises ``ZeroDivisionError``.
    - Overflow in subtraction or division raises :class:`NumerionNumericalError`.
    """
    approx_f = validate_finite_float(approx, "approx")
    ref_f = validate_finite_float(reference, "reference")

    if ref_f == 0.0:
        if approx_f == 0.0:
            return 0.0
        raise ZeroDivisionError(
            f"Relative error is undefined when reference == 0.0 and approx={approx_f!r}."
        )

    diff = abs(approx_f - ref_f)
    if not math.isfinite(diff):
        raise NumerionNumericalError(
            f"Absolute difference overflowed float64 for approx={approx_f!r}, reference={ref_f!r}."
        )
    rel = diff / abs(ref_f)
    if not math.isfinite(rel):
        raise NumerionNumericalError(
            f"Relative error overflowed float64 for approx={approx_f!r}, reference={ref_f!r}."
        )
    return rel


def _log_ratio(a: float, b: float) -> float:
    """Compute ``ln(a / b)`` for finite positive ``a, b`` with a subnormal-safe Sterbenz guard.

    When ``hi - lo <= lo`` (algebraically equivalent to ``lo >= 0.5 * hi``,
    avoiding subnormal rounding in ``0.5 * hi``), Sterbenz's Lemma guarantees
    that ``hi - lo`` is exact in IEEE-754 arithmetic and ``(hi - lo) / lo <= 1.0``,
    so ``log1p((hi - lo) / lo)`` prevents cancellation for nearby operands.
    For widely separated operands, ``log(hi) - log(lo)`` avoids ratio overflow
    or underflow.
    """
    if a == b:
        return 0.0
    if a > b:
        sign = 1.0
        hi, lo = a, b
    else:
        sign = -1.0
        hi, lo = b, a

    diff = hi - lo
    if math.isfinite(diff) and diff <= lo:
        return sign * math.log1p(diff / lo)
    return sign * (math.log(hi) - math.log(lo))


def _coerce_sequence(values: Iterable[float], name: str) -> list[float]:
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable of real numbers, not {type(values).__name__}.")
    try:
        items = list(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of real numbers.") from exc
    return [validate_finite_float(v, f"{name}[{idx}]") for idx, v in enumerate(items)]


def estimate_convergence_order(
    step_sizes: Iterable[float],
    errors: Iterable[float],
) -> tuple[float | None, ...]:
    """Estimate pairwise empirical convergence orders from ``step_sizes`` and ``errors``.

    For each consecutive pair ``(k - 1, k)``, estimates
    ``p_k = ln(e_{k-1} / e_k) / ln(h_{k-1} / h_k)``.

    Rules (NU-D008, NU-D015):
    - ``step_sizes`` and ``errors`` must have equal length ``>= 2``.
    - ``step_sizes`` must be finite, strictly positive, and strictly decreasing.
    - ``errors`` must be finite and non-negative.
    - Zero errors or non-finite computed ratios yield ``None`` for that pair.
    - Finite zero and negative empirical orders are preserved without relabeling.
    """
    h = _coerce_sequence(step_sizes, "step_sizes")
    e = _coerce_sequence(errors, "errors")

    if len(h) != len(e):
        raise NumerionValidationError(
            f"step_sizes and errors must have the same length, got {len(h)} and {len(e)}."
        )
    if len(h) < 2:
        raise NumerionValidationError(
            f"At least 2 data points are required to estimate convergence order, got {len(h)}."
        )

    for idx, hi in enumerate(h):
        if hi <= 0.0:
            raise NumerionValidationError(
                f"step_sizes must be strictly positive, got step_sizes[{idx}]={hi!r}."
            )
        if idx > 0 and not (hi < h[idx - 1]):
            raise NumerionValidationError(
                "step_sizes must be strictly decreasing; "
                f"got step_sizes[{idx - 1}]={h[idx - 1]!r}, step_sizes[{idx}]={hi!r}."
            )

    for idx, ei in enumerate(e):
        if ei < 0.0:
            raise NumerionValidationError(f"errors must be non-negative, got errors[{idx}]={ei!r}.")

    orders: list[float | None] = []
    for k in range(1, len(h)):
        e_prev, e_curr = e[k - 1], e[k]
        if e_prev == 0.0 or e_curr == 0.0:
            orders.append(None)
            continue

        num = _log_ratio(e_prev, e_curr)
        den = _log_ratio(h[k - 1], h[k])
        if den == 0.0 or not (math.isfinite(num) and math.isfinite(den)):
            orders.append(None)
            continue

        order = num / den
        orders.append(order if math.isfinite(order) else None)

    return tuple(orders)


def _validate_linear_system_operands(
    A: Any,
    x: Any,
    b: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate ``(A, x, b)`` shapes and finiteness for matrix residual/backward-error metrics."""
    A_arr = validate_real_array(A, "A", allowed_ndims=(2,), allow_empty=False)
    x_arr = validate_real_array(x, "x", allowed_ndims=(1, 2), allow_empty=False)
    b_arr = validate_real_array(b, "b", allowed_ndims=(1, 2), allow_empty=False)

    m, n = A_arr.shape
    if x_arr.ndim != b_arr.ndim:
        raise NumerionValidationError(
            f"x and b must have the same number of dimensions, got {x_arr.ndim}D and {b_arr.ndim}D."
        )
    if x_arr.shape[0] != n:
        raise NumerionValidationError(
            f"x leading dimension must match A columns ({n}), got shape {x_arr.shape}."
        )
    if b_arr.shape[0] != m:
        raise NumerionValidationError(
            f"b leading dimension must match A rows ({m}), got shape {b_arr.shape}."
        )
    if x_arr.ndim == 2 and x_arr.shape[1] != b_arr.shape[1]:
        raise NumerionValidationError(
            f"x and b must have the same number of RHS columns, "
            f"got {x_arr.shape[1]} and {b_arr.shape[1]}."
        )
    return A_arr, x_arr, b_arr


def _scaled_matrix_inf_norm(A: np.ndarray) -> tuple[float, int]:
    """Return ``(mantissa, exponent)`` such that ``||A||_inf = mantissa * 2**exponent``.

    Scaling by the maximum absolute entry avoids overflow when row sums exceed
    ``float64`` max while preserving binary exponents via ``math.frexp``.
    """
    with np.errstate(all="ignore"):
        abs_a = np.abs(A)
        a_max = float(np.max(abs_a))
        if a_max == 0.0:
            return 0.0, 0
        scaled_norm = float(np.max(np.sum(abs_a / a_max, axis=1)))
    m_a, e_a = math.frexp(a_max)
    m_s, e_s = math.frexp(scaled_norm)
    m_prod, e_prod = math.frexp(m_a * m_s)
    return m_prod, e_a + e_s + e_prod


def _safe_backward_error_scalar(
    r_norm: float,
    a_norm_m: float,
    a_norm_e: int,
    x_norm: float,
    b_norm: float,
) -> float:
    """Compute ``r_norm / (||A||_inf * x_norm + b_norm)`` without spurious overflow/underflow."""
    has_ax = (a_norm_m > 0.0) and (x_norm > 0.0)
    has_b = b_norm > 0.0

    if not has_ax and not has_b:
        if r_norm == 0.0:
            return 0.0
        raise NumerionNumericalError(
            "Normalized backward error denominator is zero while residual is nonzero."
        )

    if r_norm == 0.0:
        return 0.0

    if not has_ax:
        # Denominator is purely b_norm > 0
        m_r, e_r = math.frexp(r_norm)
        m_b, e_b = math.frexp(b_norm)
        try:
            val = math.ldexp(m_r / m_b, e_r - e_b)
        except OverflowError as exc:
            raise NumerionNumericalError("Normalized backward error overflowed float64.") from exc
        if not math.isfinite(val):
            raise NumerionNumericalError("Normalized backward error overflowed float64.")
        return val

    # Combine ||A||_inf * x_norm in binary exponent space
    m_x, e_x = math.frexp(x_norm)
    m_ax, e_ax_adj = math.frexp(a_norm_m * m_x)
    e_ax = a_norm_e + e_x + e_ax_adj

    if has_b:
        m_b, e_b = math.frexp(b_norm)
        e_max = max(e_ax, e_b)
        # Shifts <= 0 cannot overflow; large negative shifts cleanly underflow to 0.0
        denom_m = math.ldexp(m_ax, e_ax - e_max) + math.ldexp(m_b, e_b - e_max)
    else:
        e_max = e_ax
        denom_m = m_ax

    m_r, e_r = math.frexp(r_norm)
    try:
        val = math.ldexp(m_r / denom_m, e_r - e_max)
    except OverflowError as exc:
        raise NumerionNumericalError("Normalized backward error overflowed float64.") from exc
    if not math.isfinite(val):
        raise NumerionNumericalError("Normalized backward error overflowed float64.")
    return val


def residual(A: Any, x: Any, b: Any) -> np.ndarray:
    """Compute the finite-precision residual ``r = b - A @ x`` for 1D or 2D right-hand sides.

    Returns a freshly allocated ``float64`` NumPy array with the same shape as ``b``.
    Raises :class:`NumerionNumericalError` if matrix-vector multiplication or subtraction
    overflows ``float64``. Note that this is a finite-precision binary64 diagnostic,
    not an exact-arithmetic certificate: extreme-scale dot products may underflow or
    round in binary64.
    """
    A_arr, x_arr, b_arr = _validate_linear_system_operands(A, x, b)
    with np.errstate(all="ignore"):
        ax = A_arr @ x_arr
        r = b_arr - ax
        all_finite = bool(np.all(np.isfinite(r)))
    if not all_finite:
        raise NumerionNumericalError("Residual computation overflowed float64.")
    return np.array(r, dtype=np.float64, copy=True, order="C")


def normalized_backward_error(A: Any, x: Any, b: Any) -> float | np.ndarray:
    r"""Compute the normwise backward error in the infinity norm.

    For each right-hand side column:

    .. math::

        \eta(\hat{x}) = \frac{\|b - A\hat{x}\|_\infty}
                             {\|A\|_\infty \|\hat{x}\|_\infty + \|b\|_\infty}

    The corresponding forward-error bound (M00-R1 contract) is:

    .. math::

        \frac{\|\hat{x} - x\|_\infty}{\|x\|_\infty}
        \le \kappa_\infty(A) \frac{\|r\|_\infty}{\|b\|_\infty}

    Scaling is performed in binary exponent space (``math.frexp`` /
    ``math.ldexp``) so that extreme-scale products such as
    ``||A||_inf * ||x||_inf`` exceeding ``1e308`` or underflowing below
    ``1e-308`` do not spuriously overflow or underflow the denominator.

    Zero-reference policy:
    - If ``||r||_inf == 0`` and ``||A||_inf * ||x||_inf + ||b||_inf == 0``,
      returns ``0.0``.
    - If ``||r||_inf > 0`` and the denominator is ``0.0``, raises
      :class:`NumerionNumericalError`.

    Returns a Python ``float`` for 1D ``x``/``b``, or a 1D ``float64`` NumPy
    array of shape ``(k,)`` with per-column backward errors for 2D ``x``/``b``.
    """
    A_arr, x_arr, b_arr = _validate_linear_system_operands(A, x, b)
    r = residual(A_arr, x_arr, b_arr)
    a_norm_m, a_norm_e = _scaled_matrix_inf_norm(A_arr)

    with np.errstate(all="ignore"):
        if x_arr.ndim == 1:
            r_norm = float(np.max(np.abs(r)))
            x_norm = float(np.max(np.abs(x_arr)))
            b_norm = float(np.max(np.abs(b_arr)))
            return _safe_backward_error_scalar(r_norm, a_norm_m, a_norm_e, x_norm, b_norm)

        k = x_arr.shape[1]
        out = np.empty(k, dtype=np.float64)
        for col in range(k):
            r_norm = float(np.max(np.abs(r[:, col])))
            x_norm = float(np.max(np.abs(x_arr[:, col])))
            b_norm = float(np.max(np.abs(b_arr[:, col])))
            out[col] = _safe_backward_error_scalar(r_norm, a_norm_m, a_norm_e, x_norm, b_norm)
        return out
