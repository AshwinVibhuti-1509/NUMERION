"""Composite numerical integration rules for NUMERION (M01 / M01-R1 / M01-R2).

Implements explicit classical fixed-grid quadrature methods:
- :func:`trapezoidal` — composite trapezoidal rule.
- :func:`simpson` — composite Simpson's 1/3 rule (even ``n`` required).

Design policies (D-01, D-03, D-07, NU-D016, NU-D017, NU-D018, NU-D023):
- Zero third-party runtime dependencies.
- Streaming, bounded-memory accumulation via :func:`math.fsum` (no ``O(n)``
  sample list allocation).
- Integer multiplicity streaming (weights 1, 2 for trapezoidal; 1, 4, 2 for
  Simpson) combined with exponent-balanced final scaling ``(h * S) / divisor``
  avoids avoidable intermediate underflow in endpoint weighting or ``h / 3``.
- Explicit uniform-grid distortion validation compares the guarded relative
  ratio ``abs(actual - reference) / abs(reference)`` against
  ``_GRID_DISTORTION_RTOL`` (0.1%) rather than multiplying ``rtol * abs(ref)``
  (which can round up or underflow at subnormal magnitudes; NU-D023).
- Note: this guard controls *grid-spacing distortion* so composite uniform-grid
  weights remain geometrically valid; it is NOT a universal quadrature error
  bound (which depends on integrand smoothness and derivatives).
- User callback exceptions (including ``OverflowError``) propagate unmodified
  with their original exception identity.
- All input arguments are validated before the equal-bounds ``a == b`` shortcut.
- Reversed bounds (``a > b``) are supported natively with ``h = (b - a) / n < 0``.
- Signed error convention in documentation and analysis: ``exact - estimate``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from numerion._validation import (
    validate_callable,
    validate_callback_output,
    validate_finite_float,
    validate_positive_int,
)
from numerion.exceptions import (
    NonFiniteEvaluationError,
    NumerionNumericalError,
    NumerionValidationError,
)

__all__ = [
    "QuadratureResult",
    "trapezoidal",
    "simpson",
]

# Maximum tolerated relative distortion between any actual representable
# subinterval spacing (or n * h vs span) and the nominal uniform step size h.
# Ordinary well-resolved float64 grids exhibit relative rounding perturbations
# of ~1e-16 to ~1e-6; grids exceeding 1e-3 (0.1%) violate the uniform-grid
# assumption underlying composite trapezoidal and Simpson's 1/3 rules.
# This threshold controls geometric grid distortion only, not quadrature error.
_GRID_DISTORTION_RTOL: float = 1e-3


@dataclass(frozen=True)
class QuadratureResult:
    """Structured return object for composite numerical integration rules."""

    value: float
    subintervals: int
    step_size: float
    function_evaluations: int
    bounds: tuple[float, float]


def _balanced_mul_div(a: float, b: float, denom: float) -> float:
    """Compute ``(a * b) / denom`` using binary exponent balancing.

    Decomposes operands via :func:`math.frexp` so the mantissa quotient lies
    strictly in ``(0.25, 2.0)``, preventing avoidable intermediate underflow
    (such as ``h / 3`` at subnormal step sizes) or intermediate overflow before
    recombining with :func:`math.ldexp`. Does not guarantee correctly rounded
    final results for every input.
    """
    if a == 0.0 or b == 0.0:
        return 0.0
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    md, ed = math.frexp(denom)
    mantissa = (ma * mb) / md
    exponent = ea + eb - ed
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.copysign(math.inf, mantissa)


def _exceeds_relative_distortion(
    actual: float,
    reference: float,
    rtol: float = _GRID_DISTORTION_RTOL,
) -> bool:
    """Return True if ``actual`` deviates from ``reference`` beyond ``rtol``.

    Computes the guarded relative ratio ``abs(actual - reference) / abs(reference)``
    instead of comparing ``abs(actual - reference) > rtol * abs(reference)``.
    This prevents subnormal rounding of ``rtol * abs(reference)`` (for example,
    ``0.001 * (500 * ulp(0.0)) == ulp(0.0)``) from silently masking a 0.2%
    subnormal spacing distortion (NU-D023).

    Preserves signed-orientation semantics: opposite signs or a zero ``actual``
    against a nonzero ``reference`` always fail closed (relative error >= 1.0).
    Overflowing differences or ratios fail closed as well.
    """
    if not math.isfinite(actual) or not math.isfinite(reference) or reference == 0.0:
        return True
    if actual == 0.0 or (actual > 0.0) != (reference > 0.0):
        return True

    # Same-sign finite subtraction cannot overflow in IEEE-754 binary64, but
    # we still guard finiteness explicitly for defensive clarity.
    diff = abs(actual - reference)
    if not math.isfinite(diff):
        return True
    if diff == 0.0:
        return False

    ref_mag = abs(reference)
    # Hardware binary64 division is correctly rounded across both normal and
    # subnormal operands; if diff / ref_mag overflows to +inf, fail closed.
    ratio = diff / ref_mag
    if not math.isfinite(ratio):
        return True
    return ratio > rtol


def _compute_step_size(a: float, b: float, n: int) -> tuple[float, bool]:
    """Compute step size ``h = (b - a) / n`` with overflow-safe fallback.

    Returns ``(h, span_is_finite)``. Raises :class:`NumerionNumericalError`
    if ``h`` is non-finite, underflows to ``0.0`` for ``a != b``, or suffers
    material step-size rounding distortion (NU-D017 / NU-D023).
    """
    span = b - a
    span_finite = math.isfinite(span)
    if span_finite:
        h = span / n
    else:
        h = (b / n) - (a / n)

    if not math.isfinite(h):
        raise NumerionNumericalError(
            f"Quadrature step size is non-finite for bounds ({a!r}, {b!r}) and n={n}."
        )
    if h == 0.0:
        raise NumerionNumericalError(
            f"Quadrature step size underflowed to 0.0 for distinct bounds ({a!r}, {b!r}) and n={n}."
        )

    # Verify nominal n * h agrees with the actual interval span within _GRID_DISTORTION_RTOL.
    if span_finite:
        reconstructed = n * h
        if _exceeds_relative_distortion(reconstructed, span):
            raise NumerionNumericalError(
                f"Nominal uniform step size h={h!r} is materially distorted for "
                f"bounds ({a!r}, {b!r}) and n={n} (n*h={reconstructed!r} vs span={span!r})."
            )
    else:
        half_span = 0.5 * b - 0.5 * a
        half_reconstructed = n * (0.5 * h)
        if _exceeds_relative_distortion(half_reconstructed, half_span):
            raise NumerionNumericalError(
                f"Nominal uniform step size h={h!r} is materially distorted for "
                f"bounds ({a!r}, {b!r}) and n={n}."
            )

    return h, span_finite


def _grid_node(a: float, b: float, n: int, h: float, span_finite: bool, i: int) -> float:
    """Compute grid coordinate ``x_i`` with exact endpoint pinning."""
    if i == 0:
        return a
    if i == n:
        return b
    if span_finite:
        return a + i * h
    t = i / n
    return a * (1.0 - t) + b * t


def _validate_spacing(
    prev_x: float,
    x: float,
    a: float,
    b: float,
    h: float,
    i: int,
    n: int,
) -> None:
    """Verify monotonicity, interval containment, and uniform-grid resolution."""
    if not math.isfinite(x):
        raise NumerionNumericalError(f"Quadrature grid coordinate x[{i}] is non-finite ({x!r}).")
    if x == prev_x:
        raise NumerionNumericalError(
            f"Quadrature grid coordinates collapsed at index {i} (x[{i - 1}] == x[{i}] == {x!r})."
        )

    ascending = a < b
    if ascending:
        if not (x > prev_x):
            raise NumerionNumericalError(
                f"Quadrature grid lost strict monotonicity at index {i}: "
                f"x[{i - 1}]={prev_x!r}, x[{i}]={x!r}."
            )
        if i < n and not (a < x < b):
            raise NumerionNumericalError(
                f"Interior grid coordinate x[{i}]={x!r} fell outside ({a!r}, {b!r})."
            )
    else:
        if not (x < prev_x):
            raise NumerionNumericalError(
                f"Quadrature grid lost strict monotonicity at index {i}: "
                f"x[{i - 1}]={prev_x!r}, x[{i}]={x!r}."
            )
        if i < n and not (b < x < a):
            raise NumerionNumericalError(
                f"Interior grid coordinate x[{i}]={x!r} fell outside ({b!r}, {a!r})."
            )

    dx = x - prev_x
    if not math.isfinite(dx):
        # For extreme overflowing spans with n == 1, compare half-differences.
        half_dx = 0.5 * x - 0.5 * prev_x
        half_h = 0.5 * h
        if _exceeds_relative_distortion(half_dx, half_h):
            raise NumerionNumericalError(
                f"Quadrature subinterval spacing at index {i} is "
                f"non-finite or materially distorted."
            )
    elif _exceeds_relative_distortion(dx, h):
        raise NumerionNumericalError(
            f"Quadrature grid is materially distorted at index {i}: "
            f"actual spacing {dx!r} deviates from nominal step {h!r} beyond "
            f"relative tolerance {_GRID_DISTORTION_RTOL:g}."
        )


def _preflight_boundary_spacings(a: float, b: float, n: int, h: float, span_finite: bool) -> None:
    """Fail fast on distorted first/last subintervals before invoking callbacks."""
    if n >= 2:
        x1 = _grid_node(a, b, n, h, span_finite, 1)
        _validate_spacing(a, x1, a, b, h, 1, n)
        x_last_interior = _grid_node(a, b, n, h, span_finite, n - 1)
        _validate_spacing(x_last_interior, b, a, b, h, n, n)


def _stream_integer_weighted_terms(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int,
    h: float,
    span_finite: bool,
    rule: str,
    callback_exc: list[BaseException | None],
) -> Iterator[float]:
    """Yield integrand values with integer multiplicities in monotonic order ``0..n``.

    Uses repeated yields instead of ``0.5 * fx`` or ``4.0 * fx`` to prevent
    avoidable intermediate underflow (NU-D016) or single-term overflow while
    preserving ``O(1)`` streaming memory in :func:`math.fsum`. Records any
    exception raised directly by ``f`` in ``callback_exc[0]`` so the caller can
    propagate it unmodified by object identity (NU-D018).
    """
    prev_x: float | None = None

    for i in range(n + 1):
        x = _grid_node(a, b, n, h, span_finite, i)
        if not math.isfinite(x):
            raise NumerionNumericalError(
                f"Quadrature grid coordinate x[{i}] is non-finite ({x!r})."
            )
        if i > 0:
            assert prev_x is not None
            _validate_spacing(prev_x, x, a, b, h, i, n)
        prev_x = x

        try:
            raw_fx = f(x)
        except BaseException as exc:
            callback_exc[0] = exc
            raise

        fx = validate_callback_output(raw_fx, "f")
        if not math.isfinite(fx):
            raise NonFiniteEvaluationError(
                f"Callback f returned non-finite value {fx!r} at node index {i} (x={x!r})."
            )

        if rule == "trapezoidal":
            # Weights: 1, 2, 2, ..., 2, 1 (scaled later by h / 2)
            yield fx
            if 0 < i < n:
                yield fx
        else:
            # Simpson's 1/3 weights: 1, 4, 2, 4, ..., 4, 1 (scaled later by h / 3)
            if i == 0 or i == n:
                yield fx
            elif i % 2 == 1:
                yield fx
                yield fx
                yield fx
                yield fx
            else:
                yield fx
                yield fx


def _execute_quadrature(
    f: Callable[[float], float],
    a_f: float,
    b_f: float,
    n_i: int,
    rule: str,
    divisor: float,
) -> QuadratureResult:
    """Shared streaming quadrature execution path for trapezoidal and Simpson."""
    h, span_finite = _compute_step_size(a_f, b_f, n_i)
    _preflight_boundary_spacings(a_f, b_f, n_i, h, span_finite)

    callback_exc: list[BaseException | None] = [None]
    try:
        weighted_sum = math.fsum(
            _stream_integer_weighted_terms(f, a_f, b_f, n_i, h, span_finite, rule, callback_exc)
        )
    except OverflowError as exc:
        if callback_exc[0] is exc:
            raise
        raise NumerionNumericalError(
            f"Floating-point summation overflowed during {rule} integration."
        ) from exc

    if not math.isfinite(weighted_sum):
        raise NumerionNumericalError(
            f"Non-finite accumulated sum ({weighted_sum!r}) during {rule} integration."
        )

    value = _balanced_mul_div(h, weighted_sum, divisor)
    if not math.isfinite(value):
        raise NumerionNumericalError(f"Final {rule} integral estimate overflowed to {value!r}.")

    return QuadratureResult(
        value=value,
        subintervals=n_i,
        step_size=h,
        function_evaluations=n_i + 1,
        bounds=(a_f, b_f),
    )


def trapezoidal(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int,
    *,
    max_subintervals: int = 10_000_000,
) -> QuadratureResult:
    """Approximate ``integral_a^b f(x) dx`` using the composite trapezoidal rule."""
    validate_callable(f, "f")
    a_f = validate_finite_float(a, "a")
    b_f = validate_finite_float(b, "b")
    max_sub = validate_positive_int(max_subintervals, "max_subintervals", minimum=1)
    n_i = validate_positive_int(n, "n", minimum=1, maximum=max_sub)

    if a_f == b_f:
        return QuadratureResult(
            value=0.0,
            subintervals=n_i,
            step_size=0.0,
            function_evaluations=0,
            bounds=(a_f, b_f),
        )

    return _execute_quadrature(f, a_f, b_f, n_i, "trapezoidal", 2.0)


def simpson(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int,
    *,
    max_subintervals: int = 10_000_000,
) -> QuadratureResult:
    """Approximate ``integral_a^b f(x) dx`` using composite Simpson's 1/3 rule.

    Requires an even positive integer ``n`` (validated before equal-bounds handling).
    """
    validate_callable(f, "f")
    a_f = validate_finite_float(a, "a")
    b_f = validate_finite_float(b, "b")
    max_sub = validate_positive_int(max_subintervals, "max_subintervals", minimum=1)
    n_i = validate_positive_int(n, "n", minimum=1, maximum=max_sub)

    if n_i % 2 != 0:
        raise NumerionValidationError(
            f"Simpson's 1/3 rule requires an even number of subintervals, got n={n_i}."
        )

    if a_f == b_f:
        return QuadratureResult(
            value=0.0,
            subintervals=n_i,
            step_size=0.0,
            function_evaluations=0,
            bounds=(a_f, b_f),
        )

    return _execute_quadrature(f, a_f, b_f, n_i, "simpson", 3.0)
