"""Scalar root-finding algorithms for NUMERION (M01).

Implements explicit classical IEEE-754 binary64 root-finding methods:
- :func:`bisect` — bracketed bisection with candidate-specific enclosure diagnostics.
- :func:`newton` — Newton-Raphson with user-supplied derivative.
- :func:`secant` — scale-aware secant method with exponent-balanced step arithmetic.

Design policies (D-01, D-02, D-03):
- Zero third-party runtime dependencies (Python standard library only).
- Iterative non-convergence and numerical breakdowns return structured
  :class:`RootResult` / :class:`BisectionResult` objects rather than raising.
- User-callback exceptions propagate unmodified.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from numerion._validation import (
    validate_bool,
    validate_callable,
    validate_callback_output,
    validate_finite_float,
    validate_positive_int,
    validate_tolerances,
)
from numerion.exceptions import NumerionValidationError

__all__ = [
    "TerminationReason",
    "RootTraceEntry",
    "RootResult",
    "BisectionResult",
    "bisect",
    "newton",
    "secant",
]

_SECANT_CANCELLATION_FACTOR: float = 10.0 * sys.float_info.epsilon


class TerminationReason(Enum):
    """Structured termination status for scalar root-finding solvers."""

    COMPUTED_ZERO = "computed_zero"
    TOLERANCE_MET = "tolerance_met"
    RESIDUAL_TOLERANCE_MET = "residual_tolerance_met"
    MAX_ITERATIONS_REACHED = "max_iterations_reached"
    ZERO_DERIVATIVE = "zero_derivative"
    DENOMINATOR_ZERO = "denominator_zero"
    DENOMINATOR_CANCELLATION = "denominator_cancellation"
    NON_FINITE_EVALUATION = "non_finite_evaluation"
    NON_FINITE_ARITHMETIC = "non_finite_arithmetic"
    FLOATING_POINT_STAGNATION = "floating_point_stagnation"


@dataclass(frozen=True)
class RootTraceEntry:
    """Single recorded iteration snapshot for root-finding diagnostics.

    Attributes:
        iteration: Zero for an initial seed/endpoint snapshot, or ``1..max_iter``
            for completed updates.
        x: Evaluated candidate coordinate.
        fx: Evaluated residual ``f(x)``.
        step_or_enclosure: Candidate-specific enclosure (for bisection) or
            actual coordinate change ``|x_k - x_{k-1}|`` (for Newton/secant),
            or ``None`` when no update or finite enclosure exists.
    """

    iteration: int
    x: float
    fx: float
    step_or_enclosure: float | None


@dataclass(frozen=True)
class RootResult:
    """Structured return object for iterative scalar root-finding solvers."""

    root: float | None
    converged: bool
    iterations: int
    function_evaluations: int
    derivative_evaluations: int
    residual: float | None
    termination_reason: TerminationReason
    trace: tuple[RootTraceEntry, ...] | None = None


@dataclass(frozen=True)
class BisectionResult(RootResult):
    """Structured return object for :func:`bisect` with bracketing diagnostics.

    Notes:
        ``bracket_half_width`` and ``candidate_enclosure`` are computed
        IEEE-754 binary64 diagnostics, not rigorously rounded interval-arithmetic
        certifications. When midpoint stagnation forces returning an endpoint,
        ``candidate_enclosure`` reflects the full bracket width ``b - a`` rather
        than the bracket half-width.
    """

    bracket: tuple[float, float] | None = None
    bracket_half_width: float | None = None
    candidate_enclosure: float | None = None


def _effective_tolerance(atol: float, rtol: float, x: float) -> float | None:
    """Compute ``atol + rtol * abs(x)``; return ``None`` on float64 overflow."""
    scaled = rtol * abs(x)
    if not math.isfinite(scaled):
        return None
    eff = atol + scaled
    if not math.isfinite(eff):
        return None
    return eff


def _bisect_enclosure(x: float, a: float, b: float) -> float | None:
    """Compute candidate-specific enclosure ``max(x - a, b - x)`` if finite."""
    left = x - a
    right = b - x
    if math.isfinite(left) and math.isfinite(right):
        return max(left, right)
    return None


def _bisect_half_width_and_midpoint(a: float, b: float) -> tuple[float, float]:
    """Compute overflow-safe bracket half-width ``r`` and midpoint ``m`` for ``a < b``."""
    diff = b - a
    if math.isfinite(diff):
        r = 0.5 * diff
        m = a + r
    else:
        r = 0.5 * b - 0.5 * a
        m = 0.5 * a + 0.5 * b
    return r, m


def _finalize_trace(
    entries: list[RootTraceEntry],
    record_trace: bool,
) -> tuple[RootTraceEntry, ...] | None:
    return tuple(entries) if record_trace else None


def bisect(
    f: Callable[[float], float],
    a: float,
    b: float,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-12,
    ftol: float | None = None,
    max_iter: int = 100,
    record_trace: bool = False,
) -> BisectionResult:
    """Find a scalar root of ``f`` on the bracket ``[a, b]`` via bisection.

    If ``a > b``, endpoints are normalized internally so ``a < b`` and the
    left endpoint is always evaluated first.
    """
    validate_callable(f, "f")
    a_f = validate_finite_float(a, "a")
    b_f = validate_finite_float(b, "b")
    atol_f, rtol_f, ftol_f = validate_tolerances(atol, rtol, ftol)
    max_iter_i = validate_positive_int(max_iter, "max_iter", minimum=1)
    rec = validate_bool(record_trace, "record_trace")

    if a_f == b_f:
        raise NumerionValidationError(
            f"Bisection requires distinct endpoints a != b, got a={a_f!r}, b={b_f!r}."
        )
    if a_f > b_f:
        a_f, b_f = b_f, a_f

    trace_entries: list[RootTraceEntry] = []

    fa = validate_callback_output(f(a_f), "f")
    func_evals = 1
    if not math.isfinite(fa):
        return BisectionResult(
            root=None,
            converged=False,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=None,
            termination_reason=TerminationReason.NON_FINITE_EVALUATION,
            trace=_finalize_trace(trace_entries, rec),
            bracket=None,
            bracket_half_width=None,
            candidate_enclosure=None,
        )
    if fa == 0.0:
        if rec:
            trace_entries.append(RootTraceEntry(0, a_f, 0.0, 0.0))
        return BisectionResult(
            root=a_f,
            converged=True,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=0.0,
            termination_reason=TerminationReason.COMPUTED_ZERO,
            trace=_finalize_trace(trace_entries, rec),
            bracket=(a_f, a_f),
            bracket_half_width=0.0,
            candidate_enclosure=0.0,
        )
    if rec:
        trace_entries.append(RootTraceEntry(0, a_f, fa, None))

    fb = validate_callback_output(f(b_f), "f")
    func_evals = 2
    if not math.isfinite(fb):
        return BisectionResult(
            root=None,
            converged=False,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=None,
            termination_reason=TerminationReason.NON_FINITE_EVALUATION,
            trace=_finalize_trace(trace_entries, rec),
            bracket=None,
            bracket_half_width=None,
            candidate_enclosure=None,
        )
    if fb == 0.0:
        if rec:
            trace_entries.append(RootTraceEntry(0, b_f, 0.0, 0.0))
        return BisectionResult(
            root=b_f,
            converged=True,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=0.0,
            termination_reason=TerminationReason.COMPUTED_ZERO,
            trace=_finalize_trace(trace_entries, rec),
            bracket=(b_f, b_f),
            bracket_half_width=0.0,
            candidate_enclosure=0.0,
        )
    if rec:
        trace_entries.append(RootTraceEntry(0, b_f, fb, None))

    # Opposite-sign check without multiplication (avoids overflow/underflow).
    if (fa > 0.0) == (fb > 0.0):
        raise NumerionValidationError(
            "Bisection requires f(a) and f(b) to have opposite signs; "
            f"got f({a_f!r})={fa!r}, f({b_f!r})={fb!r}."
        )

    last_candidate: tuple[float, float, tuple[float, float], float, float | None] | None = None

    for k in range(1, max_iter_i + 1):
        r, m = _bisect_half_width_and_midpoint(a_f, b_f)

        # Midpoint stagnation check before callback evaluation.
        if m == a_f or m == b_f:
            if abs(fa) <= abs(fb):
                x_best, fx_best = a_f, fa
            else:
                x_best, fx_best = b_f, fb
            enc_best = _bisect_enclosure(x_best, a_f, b_f)
            eff_tol = _effective_tolerance(atol_f, rtol_f, x_best)
            if eff_tol is None:
                reason = TerminationReason.NON_FINITE_ARITHMETIC
                converged = False
            elif enc_best is not None and enc_best <= eff_tol:
                reason = TerminationReason.TOLERANCE_MET
                converged = True
            elif ftol_f is not None and abs(fx_best) <= ftol_f:
                reason = TerminationReason.RESIDUAL_TOLERANCE_MET
                converged = True
            else:
                reason = TerminationReason.FLOATING_POINT_STAGNATION
                converged = False
            return BisectionResult(
                root=x_best,
                converged=converged,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fx_best,
                termination_reason=reason,
                trace=_finalize_trace(trace_entries, rec),
                bracket=(a_f, b_f),
                bracket_half_width=r,
                candidate_enclosure=enc_best,
            )

        fm = validate_callback_output(f(m), "f")
        func_evals += 1

        if not math.isfinite(fm):
            if last_candidate is not None:
                lx, lfx, lbr, lhw, lenc = last_candidate
            else:
                if abs(fa) <= abs(fb):
                    lx, lfx = a_f, fa
                else:
                    lx, lfx = b_f, fb
                lbr = (a_f, b_f)
                lhw = r
                lenc = _bisect_enclosure(lx, a_f, b_f)
            return BisectionResult(
                root=lx,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=lfx,
                termination_reason=TerminationReason.NON_FINITE_EVALUATION,
                trace=_finalize_trace(trace_entries, rec),
                bracket=lbr,
                bracket_half_width=lhw,
                candidate_enclosure=lenc,
            )

        # Completed finite midpoint evaluation -> iteration k.
        if fm == 0.0:
            if rec:
                trace_entries.append(RootTraceEntry(k, m, 0.0, 0.0))
            return BisectionResult(
                root=m,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=0.0,
                termination_reason=TerminationReason.COMPUTED_ZERO,
                trace=_finalize_trace(trace_entries, rec),
                bracket=(m, m),
                bracket_half_width=0.0,
                candidate_enclosure=0.0,
            )

        enc_m = _bisect_enclosure(m, a_f, b_f)

        if rec:
            trace_entries.append(RootTraceEntry(k, m, fm, enc_m))

        last_candidate = (m, fm, (a_f, b_f), r, enc_m)

        eff_tol = _effective_tolerance(atol_f, rtol_f, m)
        if eff_tol is None:
            return BisectionResult(
                root=m,
                converged=False,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fm,
                termination_reason=TerminationReason.NON_FINITE_ARITHMETIC,
                trace=_finalize_trace(trace_entries, rec),
                bracket=(a_f, b_f),
                bracket_half_width=r,
                candidate_enclosure=enc_m,
            )

        if enc_m is not None and enc_m <= eff_tol:
            return BisectionResult(
                root=m,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fm,
                termination_reason=TerminationReason.TOLERANCE_MET,
                trace=_finalize_trace(trace_entries, rec),
                bracket=(a_f, b_f),
                bracket_half_width=r,
                candidate_enclosure=enc_m,
            )

        if ftol_f is not None and abs(fm) <= ftol_f:
            return BisectionResult(
                root=m,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fm,
                termination_reason=TerminationReason.RESIDUAL_TOLERANCE_MET,
                trace=_finalize_trace(trace_entries, rec),
                bracket=(a_f, b_f),
                bracket_half_width=r,
                candidate_enclosure=enc_m,
            )

        if k == max_iter_i:
            return BisectionResult(
                root=m,
                converged=False,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fm,
                termination_reason=TerminationReason.MAX_ITERATIONS_REACHED,
                trace=_finalize_trace(trace_entries, rec),
                bracket=(a_f, b_f),
                bracket_half_width=r,
                candidate_enclosure=enc_m,
            )

        if (fa > 0.0) == (fm > 0.0):
            a_f, fa = m, fm
        else:
            b_f, fb = m, fm

    # Unreachable because max_iter_i >= 1 and k == max_iter_i returns above.
    raise AssertionError("Unreachable state in bisect.")  # pragma: no cover


def newton(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-12,
    ftol: float | None = None,
    max_iter: int = 50,
    record_trace: bool = False,
) -> RootResult:
    """Find a scalar root of ``f`` starting from ``x0`` via Newton-Raphson.

    Requires an explicit user-supplied derivative callable ``df``.
    """
    validate_callable(f, "f")
    validate_callable(df, "df")
    x = validate_finite_float(x0, "x0")
    atol_f, rtol_f, ftol_f = validate_tolerances(atol, rtol, ftol)
    max_iter_i = validate_positive_int(max_iter, "max_iter", minimum=1)
    rec = validate_bool(record_trace, "record_trace")

    trace_entries: list[RootTraceEntry] = []

    fx = validate_callback_output(f(x), "f")
    func_evals = 1
    deriv_evals = 0

    if not math.isfinite(fx):
        return RootResult(
            root=None,
            converged=False,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=deriv_evals,
            residual=None,
            termination_reason=TerminationReason.NON_FINITE_EVALUATION,
            trace=_finalize_trace(trace_entries, rec),
        )

    if rec:
        trace_entries.append(RootTraceEntry(0, x, fx, None))

    if fx == 0.0:
        return RootResult(
            root=x,
            converged=True,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=deriv_evals,
            residual=0.0,
            termination_reason=TerminationReason.COMPUTED_ZERO,
            trace=_finalize_trace(trace_entries, rec),
        )

    if ftol_f is not None and abs(fx) <= ftol_f:
        return RootResult(
            root=x,
            converged=True,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=deriv_evals,
            residual=fx,
            termination_reason=TerminationReason.RESIDUAL_TOLERANCE_MET,
            trace=_finalize_trace(trace_entries, rec),
        )

    for k in range(1, max_iter_i + 1):
        dfx = validate_callback_output(df(x), "df")
        deriv_evals += 1

        if not math.isfinite(dfx):
            return RootResult(
                root=x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx,
                termination_reason=TerminationReason.NON_FINITE_EVALUATION,
                trace=_finalize_trace(trace_entries, rec),
            )

        if dfx == 0.0:
            return RootResult(
                root=x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx,
                termination_reason=TerminationReason.ZERO_DERIVATIVE,
                trace=_finalize_trace(trace_entries, rec),
            )

        step = fx / dfx
        x_next = x - step
        if not (math.isfinite(step) and math.isfinite(x_next)):
            return RootResult(
                root=x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx,
                termination_reason=TerminationReason.NON_FINITE_ARITHMETIC,
                trace=_finalize_trace(trace_entries, rec),
            )

        # Unchanged iterate with nonzero residual and unsatisfied ftol -> stagnation.
        if x_next == x:
            return RootResult(
                root=x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx,
                termination_reason=TerminationReason.FLOATING_POINT_STAGNATION,
                trace=_finalize_trace(trace_entries, rec),
            )

        fx_next = validate_callback_output(f(x_next), "f")
        func_evals += 1

        if not math.isfinite(fx_next):
            return RootResult(
                root=x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx,
                termination_reason=TerminationReason.NON_FINITE_EVALUATION,
                trace=_finalize_trace(trace_entries, rec),
            )

        raw_diff = x_next - x
        delta_x: float | None = abs(raw_diff) if math.isfinite(raw_diff) else None

        if rec:
            trace_entries.append(RootTraceEntry(k, x_next, fx_next, delta_x))

        if fx_next == 0.0:
            return RootResult(
                root=x_next,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=0.0,
                termination_reason=TerminationReason.COMPUTED_ZERO,
                trace=_finalize_trace(trace_entries, rec),
            )

        if delta_x is None:
            return RootResult(
                root=x_next,
                converged=False,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx_next,
                termination_reason=TerminationReason.NON_FINITE_ARITHMETIC,
                trace=_finalize_trace(trace_entries, rec),
            )

        eff_tol = _effective_tolerance(atol_f, rtol_f, x_next)
        if eff_tol is None:
            return RootResult(
                root=x_next,
                converged=False,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx_next,
                termination_reason=TerminationReason.NON_FINITE_ARITHMETIC,
                trace=_finalize_trace(trace_entries, rec),
            )

        if delta_x <= eff_tol:
            return RootResult(
                root=x_next,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx_next,
                termination_reason=TerminationReason.TOLERANCE_MET,
                trace=_finalize_trace(trace_entries, rec),
            )

        if ftol_f is not None and abs(fx_next) <= ftol_f:
            return RootResult(
                root=x_next,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=deriv_evals,
                residual=fx_next,
                termination_reason=TerminationReason.RESIDUAL_TOLERANCE_MET,
                trace=_finalize_trace(trace_entries, rec),
            )

        x, fx = x_next, fx_next

    return RootResult(
        root=x,
        converged=False,
        iterations=max_iter_i,
        function_evaluations=func_evals,
        derivative_evaluations=deriv_evals,
        residual=fx,
        termination_reason=TerminationReason.MAX_ITERATIONS_REACHED,
        trace=_finalize_trace(trace_entries, rec),
    )


def _secant_balanced_step(fx1: float, dx: float, denom: float) -> float:
    """Compute ``(fx1 * dx) / denom`` using binary exponent balancing.

    Decomposes operands via :func:`math.frexp` so the mantissa quotient lies
    strictly in ``(0.25, 2.0)``, reducing avoidable intermediate overflow or
    underflow before recombining with :func:`math.ldexp`. This does not
    guarantee correctly rounded final results for every input.
    """
    mf, ef = math.frexp(fx1)
    mdx, edx = math.frexp(dx)
    md, ed = math.frexp(denom)
    mantissa = (mf * mdx) / md
    exponent = ef + edx - ed
    try:
        return math.ldexp(mantissa, exponent)
    except OverflowError:
        return math.copysign(math.inf, mantissa)


def secant(
    f: Callable[[float], float],
    x0: float,
    x1: float,
    *,
    atol: float = 1e-12,
    rtol: float = 1e-12,
    ftol: float | None = None,
    max_iter: int = 50,
    record_trace: bool = False,
) -> RootResult:
    """Find a scalar root of ``f`` starting from distinct seeds ``x0, x1`` via secant method."""
    validate_callable(f, "f")
    x0_f = validate_finite_float(x0, "x0")
    x1_f = validate_finite_float(x1, "x1")
    atol_f, rtol_f, ftol_f = validate_tolerances(atol, rtol, ftol)
    max_iter_i = validate_positive_int(max_iter, "max_iter", minimum=1)
    rec = validate_bool(record_trace, "record_trace")

    if x0_f == x1_f:
        raise NumerionValidationError(
            f"Secant method requires distinct initial guesses x0 != x1, got {x0_f!r}."
        )

    trace_entries: list[RootTraceEntry] = []

    fx0 = validate_callback_output(f(x0_f), "f")
    func_evals = 1
    if not math.isfinite(fx0):
        return RootResult(
            root=None,
            converged=False,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=None,
            termination_reason=TerminationReason.NON_FINITE_EVALUATION,
            trace=_finalize_trace(trace_entries, rec),
        )

    if rec:
        trace_entries.append(RootTraceEntry(0, x0_f, fx0, None))

    if fx0 == 0.0:
        return RootResult(
            root=x0_f,
            converged=True,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=0.0,
            termination_reason=TerminationReason.COMPUTED_ZERO,
            trace=_finalize_trace(trace_entries, rec),
        )

    if ftol_f is not None and abs(fx0) <= ftol_f:
        return RootResult(
            root=x0_f,
            converged=True,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=fx0,
            termination_reason=TerminationReason.RESIDUAL_TOLERANCE_MET,
            trace=_finalize_trace(trace_entries, rec),
        )

    fx1 = validate_callback_output(f(x1_f), "f")
    func_evals = 2
    if not math.isfinite(fx1):
        # Preserve already-verified finite candidate (x0_f, fx0) per NU-D013.
        return RootResult(
            root=x0_f,
            converged=False,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=fx0,
            termination_reason=TerminationReason.NON_FINITE_EVALUATION,
            trace=_finalize_trace(trace_entries, rec),
        )

    if rec:
        trace_entries.append(RootTraceEntry(0, x1_f, fx1, None))

    if fx1 == 0.0:
        return RootResult(
            root=x1_f,
            converged=True,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=0.0,
            termination_reason=TerminationReason.COMPUTED_ZERO,
            trace=_finalize_trace(trace_entries, rec),
        )

    if ftol_f is not None and abs(fx1) <= ftol_f:
        return RootResult(
            root=x1_f,
            converged=True,
            iterations=0,
            function_evaluations=func_evals,
            derivative_evaluations=0,
            residual=fx1,
            termination_reason=TerminationReason.RESIDUAL_TOLERANCE_MET,
            trace=_finalize_trace(trace_entries, rec),
        )

    prev_x, prev_fx = x0_f, fx0
    curr_x, curr_fx = x1_f, fx1

    for k in range(1, max_iter_i + 1):
        denom = curr_fx - prev_fx
        dx = curr_x - prev_x
        if not (math.isfinite(denom) and math.isfinite(dx)):
            return RootResult(
                root=curr_x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=curr_fx,
                termination_reason=TerminationReason.NON_FINITE_ARITHMETIC,
                trace=_finalize_trace(trace_entries, rec),
            )

        if denom == 0.0:
            return RootResult(
                root=curr_x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=curr_fx,
                termination_reason=TerminationReason.DENOMINATOR_ZERO,
                trace=_finalize_trace(trace_entries, rec),
            )

        # Scale-aware relative cancellation safeguard (engineering guard).
        scale = max(abs(curr_fx), abs(prev_fx))
        if abs(denom) <= _SECANT_CANCELLATION_FACTOR * scale:
            return RootResult(
                root=curr_x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=curr_fx,
                termination_reason=TerminationReason.DENOMINATOR_CANCELLATION,
                trace=_finalize_trace(trace_entries, rec),
            )

        step = _secant_balanced_step(curr_fx, dx, denom)
        x_next = curr_x - step
        if not (math.isfinite(step) and math.isfinite(x_next)):
            return RootResult(
                root=curr_x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=curr_fx,
                termination_reason=TerminationReason.NON_FINITE_ARITHMETIC,
                trace=_finalize_trace(trace_entries, rec),
            )

        if x_next == curr_x:
            return RootResult(
                root=curr_x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=curr_fx,
                termination_reason=TerminationReason.FLOATING_POINT_STAGNATION,
                trace=_finalize_trace(trace_entries, rec),
            )

        fx_next = validate_callback_output(f(x_next), "f")
        func_evals += 1
        if not math.isfinite(fx_next):
            return RootResult(
                root=curr_x,
                converged=False,
                iterations=k - 1,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=curr_fx,
                termination_reason=TerminationReason.NON_FINITE_EVALUATION,
                trace=_finalize_trace(trace_entries, rec),
            )

        raw_diff = x_next - curr_x
        delta_x: float | None = abs(raw_diff) if math.isfinite(raw_diff) else None

        if rec:
            trace_entries.append(RootTraceEntry(k, x_next, fx_next, delta_x))

        if fx_next == 0.0:
            return RootResult(
                root=x_next,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=0.0,
                termination_reason=TerminationReason.COMPUTED_ZERO,
                trace=_finalize_trace(trace_entries, rec),
            )

        if delta_x is None:
            return RootResult(
                root=x_next,
                converged=False,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fx_next,
                termination_reason=TerminationReason.NON_FINITE_ARITHMETIC,
                trace=_finalize_trace(trace_entries, rec),
            )

        eff_tol = _effective_tolerance(atol_f, rtol_f, x_next)
        if eff_tol is None:
            return RootResult(
                root=x_next,
                converged=False,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fx_next,
                termination_reason=TerminationReason.NON_FINITE_ARITHMETIC,
                trace=_finalize_trace(trace_entries, rec),
            )

        if delta_x <= eff_tol:
            return RootResult(
                root=x_next,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fx_next,
                termination_reason=TerminationReason.TOLERANCE_MET,
                trace=_finalize_trace(trace_entries, rec),
            )

        if ftol_f is not None and abs(fx_next) <= ftol_f:
            return RootResult(
                root=x_next,
                converged=True,
                iterations=k,
                function_evaluations=func_evals,
                derivative_evaluations=0,
                residual=fx_next,
                termination_reason=TerminationReason.RESIDUAL_TOLERANCE_MET,
                trace=_finalize_trace(trace_entries, rec),
            )

        prev_x, prev_fx = curr_x, curr_fx
        curr_x, curr_fx = x_next, fx_next

    return RootResult(
        root=curr_x,
        converged=False,
        iterations=max_iter_i,
        function_evaluations=func_evals,
        derivative_evaluations=0,
        residual=curr_fx,
        termination_reason=TerminationReason.MAX_ITERATIONS_REACHED,
        trace=_finalize_trace(trace_entries, rec),
    )
