"""Dense pivoted linear algebra solvers implemented explicitly in NumPy (M02).

Provides:
- :class:`LUFactorization`
- :class:`LinearSolveResult`
- :func:`lu_factor`
- :func:`forward_substitute`
- :func:`backward_substitute`
- :func:`lu_solve`
- :func:`gaussian_solve`

Factorization convention:
    ``P A = L U``, represented via the 1D pivot index vector ``pivots`` such
    that ``A[pivots, :] ≈ L @ U`` and ``P b = b[pivots]``. This is the
    standard textbook row-permutation convention (the inverse permutation of
    SciPy's ``A = P_scipy L U``).

No external linear-algebra solver routines (such as ``numpy.linalg.*`` or
``scipy.linalg.*``) are called.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from numerion._array_validation import (
    make_readonly,
    validate_bool_flag,
    validate_non_negative_tol,
    validate_rhs,
    validate_square_matrix,
)
from numerion.analysis import normalized_backward_error, residual
from numerion.exceptions import (
    NumerionNumericalError,
    NumerionValidationError,
    SingularMatrixError,
)

__all__ = [
    "LUFactorization",
    "LinearSolveResult",
    "lu_factor",
    "forward_substitute",
    "backward_substitute",
    "lu_solve",
    "gaussian_solve",
]

_EPS = float(np.finfo(np.float64).eps)
_DBL_MIN = float(sys.float_info.min)  # Smallest positive normal binary64 (~2.225e-308)
_SAFE_MIN = 1e-140
_SAFE_MAX = 1e140


@dataclass(frozen=True)
class LUFactorization:
    """Frozen LU factorization with defensive read-only NumPy arrays (``A[pivots, :] ≈ L @ U``)."""

    pivots: np.ndarray
    L: np.ndarray
    U: np.ndarray
    swap_count: int
    matrix_inf_norm: float
    min_abs_pivot: float
    near_singular: bool


@dataclass(frozen=True)
class LinearSolveResult:
    """Frozen solve result with defensive read-only NumPy arrays from LU/Gaussian solves."""

    solution: np.ndarray
    residual: np.ndarray | None
    residual_inf_norm: float | np.ndarray | None
    normalized_backward_error: float | np.ndarray | None
    swap_count: int


def _le_scaled_product(lhs: float, factor: float, norm: float) -> bool:
    """Return the exact truth of ``lhs <= factor * norm`` for supplied binary64 operands.

    Uses exact bounded binary64 integer significands (53 bits each, product up
    to 106 bits) and binary exponents via ``math.frexp`` / ``math.ldexp`` so
    that neither overflow, underflow, nor intermediate mantissa rounding can
    alter boundary decisions (NU-D030).

    Preconditions: ``lhs >= 0``, ``factor >= 0``, ``norm > 0``, all finite.
    """
    if lhs == 0.0:
        return True
    if factor == 0.0:
        return False

    m_l, e_l = math.frexp(lhs)
    m_f, e_f = math.frexp(factor)
    m_n, e_n = math.frexp(norm)

    # Exact 53-bit integer significands in [2**52, 2**53 - 1]:
    # x == int_sig * 2**(e - 53) identically for all finite positive binary64 x.
    a = int(math.ldexp(m_l, 53))
    b = int(math.ldexp(m_f, 53))
    c = int(math.ldexp(m_n, 53))

    # Compare a * 2**(e_l - 53) <= (b * c) * 2**(e_f + e_n - 106)
    # <=> a * 2**(e_l - e_f - e_n + 53) <= b * c
    shift = e_l - e_f - e_n + 53
    # a in [2**52, 2**53 - 1], b*c in [2**104, 2**106 - 1]
    if shift > 54:
        return False
    if shift < 50:
        return True
    return (a << shift) <= (b * c)


def _is_exact_subnormal_product(a: float, b: float) -> bool:
    """Return True iff finite nonzero ``a * b`` is an exact multiple of ``2**-1074``."""
    m_a, e_a = math.frexp(abs(a))
    m_b, e_b = math.frexp(abs(b))
    sig_a = int(math.ldexp(m_a, 53))
    sig_b = int(math.ldexp(m_b, 53))
    # |a * b| / 2**-1074 == (sig_a * sig_b) * 2**(e_a + e_b - 106 + 1074)
    shift = e_a + e_b + 968
    if shift >= 0:
        return True
    prod = sig_a * sig_b
    neg_shift = -shift
    if neg_shift >= prod.bit_length():
        return False
    return (prod & ((1 << neg_shift) - 1)) == 0


def _check_schur_product_underflow(
    multipliers: np.ndarray,
    pivot_tail: np.ndarray,
    target_block: np.ndarray,
    prod_block: np.ndarray,
    col_idx: int,
) -> None:
    """Reject consequential underflow or inexact boundary/subnormal Schur products.

    Any nonzero product ``m * p`` falling at or below ``DBL_MIN`` (whether
    operands are normal or subnormal, including subnormal products that round
    upward to the smallest normal number ``DBL_MIN``) is verified for exact
    binary64 representability. Exact representable subnormal and smallest-normal
    products are preserved; zero-flushed or inexact products at or below the
    normal/subnormal boundary that are consequential relative to the target
    entry ``U[i, j]`` raise :class:`NumerionNumericalError`.
    """
    with np.errstate(all="ignore"):
        abs_m = np.abs(multipliers)
        abs_p = np.abs(pivot_tail)
        abs_prod = np.abs(prod_block)
        nonzero_pair = (abs_m[:, None] > 0.0) & (abs_p[None, :] > 0.0)
        suspect = nonzero_pair & (abs_prod <= _DBL_MIN)

    if not bool(np.any(suspect)):
        return

    rows, cols = np.nonzero(suspect)
    for r_off, c_off in zip(rows, cols, strict=True):
        m_val = abs(float(multipliers[r_off]))
        p_val = abs(float(pivot_tail[c_off]))
        prod_val = abs(float(prod_block[r_off, c_off]))
        if prod_val > 0.0 and _is_exact_subnormal_product(m_val, p_val):
            continue
        t_val = abs(float(target_block[r_off, c_off]))
        _, e_m = math.frexp(m_val)
        _, e_p = math.frexp(p_val)
        e_prod = e_m + e_p
        if t_val == 0.0:
            raise NumerionNumericalError(
                "Inexact normal/subnormal-boundary or underflowed LU Schur-complement product at "
                f"elimination step (row={col_idx + 1 + int(r_off)}, col={col_idx}) "
                "would silently corrupt a zero trailing entry."
            )
        _, e_t = math.frexp(t_val)
        if e_prod >= e_t - 53:
            raise NumerionNumericalError(
                "Inexact normal/subnormal-boundary or underflowed LU Schur-complement product at "
                f"elimination step (row={col_idx + 1 + int(r_off)}, col={col_idx}) "
                "would silently corrupt a consequential trailing entry."
            )


def lu_factor(A: Any, *, singular_tol: float = 0.0) -> LUFactorization:
    """Compute the partial-pivoting LU factorization ``P A = L U``.

    Parameters
    ----------
    A:
        Non-empty square 2D finite real array-like of shape ``(n, n)``.
    singular_tol:
        Non-negative relative singularity threshold. A pivot with
        ``|pivot| == 0`` or ``|pivot| <= singular_tol * ||A||_inf`` (evaluated
        without product-rounding drift on the supplied binary64 operands, where
        ``||A||_inf`` is the computed binary64 matrix infinity norm) raises
        :class:`SingularMatrixError`. When ``singular_tol == 0.0`` (default),
        only exact zero pivots are rejected as singular.

    Returns
    -------
    LUFactorization
        Frozen dataclass containing fresh NumPy arrays marked read-only
        (``writeable = False`` as a defensive guard against accidental caller
        mutation) satisfying ``A[pivots, :] ≈ L @ U``.

    Raises
    ------
    NumerionNumericalError
        If ``||A||_inf`` overflows, a nonzero subdiagonal elimination
        multiplier underflows into subnormal or zero range (``|m| < DBL_MIN``,
        which would corrupt reusable ``L`` storage), a Schur-complement
        product suffers consequential underflow, or an elimination update
        overflows float64.
    """
    A_arr = validate_square_matrix(A, "A")
    tol = validate_non_negative_tol(singular_tol, "singular_tol")
    n = A_arr.shape[0]

    with np.errstate(all="ignore"):
        row_sums = np.sum(np.abs(A_arr), axis=1)
        matrix_inf_norm = float(np.max(row_sums))
    if not math.isfinite(matrix_inf_norm):
        raise NumerionNumericalError("Matrix infinity norm ||A||_inf overflowed float64.")
    if matrix_inf_norm == 0.0:
        raise SingularMatrixError("Matrix A is identically zero and therefore singular.")

    U = A_arr.copy()
    L = np.eye(n, dtype=np.float64)
    pivots = np.arange(n, dtype=np.int64)
    swap_count = 0
    min_abs_pivot = math.inf

    for k in range(n):
        # Deterministic partial pivoting: np.argmax selects the first maximum index
        with np.errstate(all="ignore"):
            col_abs = np.abs(U[k:, k])
            rel_idx = int(np.argmax(col_abs))
        pivot_row = k + rel_idx
        pivot_val = float(U[pivot_row, k])
        abs_pivot = abs(pivot_val)

        if not math.isfinite(abs_pivot):
            raise NumerionNumericalError(f"Non-finite pivot encountered at column {k}.")

        if abs_pivot == 0.0 or _le_scaled_product(abs_pivot, tol, matrix_inf_norm):
            raise SingularMatrixError(
                f"Matrix is singular (or below singular_tol={tol!r}) at step {k}: "
                f"|pivot|={abs_pivot!r}, ||A||_inf={matrix_inf_norm!r}."
            )

        if abs_pivot < min_abs_pivot:
            min_abs_pivot = abs_pivot

        if pivot_row != k:
            # Swap rows in U
            tmp_u = U[k, :].copy()
            U[k, :] = U[pivot_row, :]
            U[pivot_row, :] = tmp_u
            # Mandatory late row swap of previously computed L multipliers
            if k > 0:
                tmp_l = L[k, :k].copy()
                L[k, :k] = L[pivot_row, :k]
                L[pivot_row, :k] = tmp_l
            # Record permutation swap
            pivots[k], pivots[pivot_row] = pivots[pivot_row], pivots[k]
            swap_count += 1

        if k + 1 < n:
            subcol = U[k + 1 :, k].copy()
            with np.errstate(all="ignore"):
                multipliers = subcol / pivot_val
                all_mult_finite = bool(np.all(np.isfinite(multipliers)))
            if not all_mult_finite:
                raise NumerionNumericalError(
                    f"LU elimination multipliers overflowed float64 at step {k}."
                )

            # NU-D026: Reject any nonzero subdiagonal entry whose multiplier
            # underflows to 0.0 or into the precision-degraded subnormal range
            # (|m| < DBL_MIN), regardless of whether the immediate Schur-complement
            # update appears small. Exact zero subdiagonal entries remain 0.0.
            with np.errstate(all="ignore"):
                bad_mult_mask = (subcol != 0.0) & (np.abs(multipliers) < _DBL_MIN)
            if bool(np.any(bad_mult_mask)):
                bad_off = int(np.flatnonzero(bad_mult_mask)[0])
                row_i = k + 1 + bad_off
                raise NumerionNumericalError(
                    "LU multiplier underflowed to zero or subnormal float64 range "
                    f"at elimination step (row={row_i}, col={k}): "
                    f"subdiagonal={float(subcol[bad_off])!r}, pivot={pivot_val!r}, "
                    f"multiplier={float(multipliers[bad_off])!r}. "
                    "Reusable binary64 L storage cannot accurately represent this factor."
                )

            pivot_tail = U[k, k + 1 :]
            with np.errstate(all="ignore"):
                prod_block = np.outer(multipliers, pivot_tail)
            _check_schur_product_underflow(
                multipliers,
                pivot_tail,
                U[k + 1 :, k + 1 :],
                prod_block,
                k,
            )

            L[k + 1 :, k] = multipliers
            U[k + 1 :, k] = 0.0
            with np.errstate(all="ignore"):
                U[k + 1 :, k + 1 :] -= prod_block
                all_u_finite = bool(np.all(np.isfinite(U[k + 1 :, k + 1 :])))
            if not all_u_finite:
                raise NumerionNumericalError(
                    f"LU Schur-complement update overflowed float64 at step {k}."
                )

    near_singular = _le_scaled_product(min_abs_pivot, n * _EPS, matrix_inf_norm)

    return LUFactorization(
        pivots=make_readonly(pivots),
        L=make_readonly(L),
        U=make_readonly(U),
        swap_count=swap_count,
        matrix_inf_norm=matrix_inf_norm,
        min_abs_pivot=min_abs_pivot,
        near_singular=near_singular,
    )


def _sum_scaled_terms(terms: list[tuple[float, int]]) -> tuple[float, int]:
    """Sum ``sum_k m_k * 2**e_k`` in binary exponent space without spurious underflow/overflow.

    Returns ``(mantissa_sum, base_exponent)`` where ``mantissa_sum == 0.0``
    indicates an exact zero sum. Handles leading-term cancellation that exposes
    smaller deferred terms separated by more than 1020 binary exponents.
    """
    if not terms:
        return 0.0, 0
    remaining = terms
    while remaining:
        e_max = max(e for _, e in remaining)
        active: list[float] = []
        deferred: list[tuple[float, int]] = []
        for m_val, e_val in remaining:
            shift = e_val - e_max
            if shift >= -1020:
                active.append(math.ldexp(m_val, shift))
            else:
                deferred.append((m_val, e_val))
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


def _is_exact_subnormal_quotient(
    m_s: float,
    e_num: int,
    diag: float,
    unit_diag: bool,
    val: float,
) -> bool:
    """Return True iff ``(m_s * 2**e_num) / diag == val`` identically in binary64."""
    sig_s = int(math.ldexp(abs(m_s), 53))
    m_v, e_v = math.frexp(abs(val))
    sig_v = int(math.ldexp(m_v, 53))
    if unit_diag:
        sig_d = 1 << 52
        e_d = 1
    else:
        m_d, e_d = math.frexp(abs(diag))
        sig_d = int(math.ldexp(m_d, 53))
    # Compare sig_s * 2**(e_num - 53) == (sig_v * sig_d) * 2**(e_v + e_d - 106)
    diff_e = e_num - e_v - e_d + 53
    rhs = sig_v * sig_d
    if diff_e >= 0:
        if diff_e > 120:
            return False
        return (sig_s << diff_e) == rhs
    neg_diff = -diff_e
    if neg_diff > 120:
        return False
    return sig_s == (rhs << neg_diff)


def _solve_triangular_entry_balanced(
    row_vec: np.ndarray,
    sol_col: np.ndarray,
    b_val: float,
    diag: float,
    unit_diag: bool,
    row_idx: int,
    direction: str,
    *,
    reject_subnormal_loss: bool = False,
) -> float:
    """Compute ``(b_val - dot(row_vec, sol_col)) / diag`` in binary exponent space (NU-D027/035)."""
    terms: list[tuple[float, int]] = []
    if b_val != 0.0:
        terms.append(math.frexp(b_val))
    for k in range(row_vec.shape[0]):
        t_ij = float(row_vec[k])
        x_j = float(sol_col[k])
        if t_ij == 0.0 or x_j == 0.0:
            continue
        m_t, e_t = math.frexp(t_ij)
        m_x, e_x = math.frexp(x_j)
        # Negate because recurrence is b_i - sum(T[i, j] * x[j])
        terms.append((-(m_t * m_x), e_t + e_x))

    s_val, e_base = _sum_scaled_terms(terms)
    if s_val == 0.0:
        return 0.0

    m_s, e_s = math.frexp(s_val)
    e_num = e_base + e_s
    if unit_diag:
        m_q, e_q = m_s, e_num
    else:
        m_d, e_d = math.frexp(diag)
        m_q = m_s / m_d
        e_q = e_num - e_d

    try:
        val = math.ldexp(m_q, e_q)
    except OverflowError as exc:
        raise NumerionNumericalError(
            f"{direction} substitution overflowed float64 at row {row_idx}."
        ) from exc
    if not math.isfinite(val):
        raise NumerionNumericalError(
            f"{direction} substitution overflowed float64 at row {row_idx}."
        )

    # NU-D035 / NU-D037: Reject nonzero intermediate entries that underflow to
    # zero or round inexactly at or below the binary64 normal/subnormal boundary
    # before feeding a subsequent recurrence or triangular solve.
    if reject_subnormal_loss and abs(val) <= _DBL_MIN:
        if val == 0.0:
            raise NumerionNumericalError(
                f"{direction} substitution intermediate at row {row_idx} underflowed "
                "from a nonzero value to 0.0 in binary64 storage."
            )
        if not _is_exact_subnormal_quotient(m_s, e_num, diag, unit_diag, val):
            raise NumerionNumericalError(
                f"{direction} substitution intermediate at row {row_idx} rounded "
                "inexactly at or below the binary64 normal/subnormal boundary."
            )
    return val


def _is_array_extreme(arr: np.ndarray) -> bool:
    """Return True if any nonzero entry has magnitude outside ``[_SAFE_MIN, _SAFE_MAX]``."""
    with np.errstate(all="ignore"):
        abs_a = np.abs(arr)
        nz = abs_a > 0.0
        if not bool(np.any(nz)):
            return False
        return bool(np.any((abs_a < _SAFE_MIN) & nz) or np.any(abs_a > _SAFE_MAX))


def _forward_substitute_impl(
    L_arr: np.ndarray,
    b_arr: np.ndarray,
    is_1d: bool,
    unit_diag: bool,
    *,
    stage_intermediate: bool = False,
) -> np.ndarray:
    """Internal forward substitution with optional cross-stage intermediate guard (NU-D035)."""
    n = L_arr.shape[0]
    with np.errstate(all="ignore"):
        abs_L = np.abs(L_arr)
        nz_L = abs_L > 0.0
        row_L_extreme = np.any(((abs_L < _SAFE_MIN) & nz_L) | (abs_L > _SAFE_MAX), axis=1)

    y = np.zeros_like(b_arr, dtype=np.float64)
    y_extreme = False

    for i in range(n):
        diag = 1.0 if unit_diag else float(L_arr[i, i])
        if not unit_diag and diag == 0.0:
            raise SingularMatrixError(
                f"Lower-triangular matrix L has a zero diagonal entry at row {i}."
            )

        reject_sub = stage_intermediate or (i + 1 < n and bool(np.any(L_arr[i + 1 :, i] != 0.0)))

        b_row_extreme = (
            (
                b_arr[i] != 0.0
                and (abs(float(b_arr[i])) < _SAFE_MIN or abs(float(b_arr[i])) > _SAFE_MAX)
            )
            if is_1d
            else _is_array_extreme(b_arr[i])
        )
        diag_extreme = (not unit_diag) and (abs(diag) < _SAFE_MIN or abs(diag) > _SAFE_MAX)
        use_balanced = (
            bool(row_L_extreme[i]) or b_row_extreme or diag_extreme or (i > 0 and y_extreme)
        )

        if not use_balanced:
            with np.errstate(all="ignore"):
                if i == 0:
                    rhs = b_arr[0].copy() if not is_1d else float(b_arr[0])
                else:
                    rhs = b_arr[i] - (L_arr[i, :i] @ y[:i])
                val = rhs if unit_diag else (rhs / diag)
                val_ok = bool(np.all(np.isfinite(val)))
                if val_ok and reject_sub:
                    abs_v = np.abs(val)
                    suspect = ((abs_v > 0.0) & (abs_v <= _DBL_MIN)) | (
                        (abs_v == 0.0) & (rhs != 0.0)
                    )
                    if bool(np.any(suspect)):
                        val_ok = False
            if not val_ok:
                use_balanced = True

        if use_balanced:
            row_vec = L_arr[i, :i]
            if is_1d:
                val = _solve_triangular_entry_balanced(
                    row_vec,
                    y[:i],
                    float(b_arr[i]),
                    diag,
                    unit_diag,
                    i,
                    "Forward",
                    reject_subnormal_loss=reject_sub,
                )
            else:
                k_cols = b_arr.shape[1]
                val_arr = np.empty(k_cols, dtype=np.float64)
                for c in range(k_cols):
                    val_arr[c] = _solve_triangular_entry_balanced(
                        row_vec,
                        y[:i, c],
                        float(b_arr[i, c]),
                        diag,
                        unit_diag,
                        i,
                        "Forward",
                        reject_subnormal_loss=reject_sub,
                    )
                val = val_arr

        y[i] = val
        if not y_extreme:
            if is_1d:
                fv = float(val)
                if fv != 0.0 and (abs(fv) < _SAFE_MIN or abs(fv) > _SAFE_MAX):
                    y_extreme = True
            elif _is_array_extreme(val):
                y_extreme = True

    return y


def forward_substitute(
    L: Any,
    b: Any,
    *,
    unit_diagonal: bool = False,
) -> np.ndarray:
    """Solve the lower-triangular system ``L y = b`` via forward substitution.

    Supports both 1D ``(n,)`` and 2D ``(n, k)`` (``k >= 1``) right-hand sides.
    Uses a vectorized fast path for ordinary scales and automatically switches
    to exponent-balanced row accumulation on extreme-scale rows to avoid
    spurious within-row intermediate underflow or overflow (NU-D027). Rejects
    nonzero intermediate entries that underflow to zero or round inexactly at or
    below the binary64 normal/subnormal boundary before feeding a later
    recurrence (NU-D035, NU-D037, NU-D038).
    """
    L_arr = validate_square_matrix(L, "L")
    n = L_arr.shape[0]
    b_arr, is_1d = validate_rhs(b, n, "b")
    unit_diag = validate_bool_flag(unit_diagonal, "unit_diagonal")

    if bool(np.any(np.triu(L_arr, k=1) != 0.0)):
        raise NumerionValidationError(
            "L must be lower triangular (all entries strictly above the diagonal must be zero)."
        )

    return _forward_substitute_impl(L_arr, b_arr, is_1d, unit_diag, stage_intermediate=False)


def backward_substitute(U: Any, b: Any) -> np.ndarray:
    """Solve the upper-triangular system ``U x = b`` via backward substitution.

    Supports both 1D ``(n,)`` and 2D ``(n, k)`` (``k >= 1``) right-hand sides.
    Uses a vectorized fast path for ordinary scales and automatically switches
    to exponent-balanced row accumulation on extreme-scale rows to avoid
    spurious within-row intermediate underflow or overflow (NU-D027). Rejects
    nonzero intermediate entries that underflow to zero or round inexactly at or
    below the binary64 normal/subnormal boundary before feeding a later
    recurrence (NU-D035, NU-D037, NU-D038).
    """
    U_arr = validate_square_matrix(U, "U")
    n = U_arr.shape[0]
    b_arr, is_1d = validate_rhs(b, n, "b")

    if bool(np.any(np.tril(U_arr, k=-1) != 0.0)):
        raise NumerionValidationError(
            "U must be upper triangular (all entries strictly below the diagonal must be zero)."
        )

    with np.errstate(all="ignore"):
        abs_U = np.abs(U_arr)
        nz_U = abs_U > 0.0
        row_U_extreme = np.any(((abs_U < _SAFE_MIN) & nz_U) | (abs_U > _SAFE_MAX), axis=1)

    x = np.zeros_like(b_arr, dtype=np.float64)
    x_extreme = False

    for i in range(n - 1, -1, -1):
        diag = float(U_arr[i, i])
        if diag == 0.0:
            raise SingularMatrixError(
                f"Upper-triangular matrix U has a zero diagonal entry at row {i}."
            )

        reject_sub = i > 0 and bool(np.any(U_arr[:i, i] != 0.0))

        b_row_extreme = (
            (
                b_arr[i] != 0.0
                and (abs(float(b_arr[i])) < _SAFE_MIN or abs(float(b_arr[i])) > _SAFE_MAX)
            )
            if is_1d
            else _is_array_extreme(b_arr[i])
        )
        diag_extreme = abs(diag) < _SAFE_MIN or abs(diag) > _SAFE_MAX
        use_balanced = (
            bool(row_U_extreme[i]) or b_row_extreme or diag_extreme or (i < n - 1 and x_extreme)
        )

        if not use_balanced:
            with np.errstate(all="ignore"):
                if i == n - 1:
                    rhs = b_arr[i].copy() if not is_1d else float(b_arr[i])
                else:
                    rhs = b_arr[i] - (U_arr[i, i + 1 :] @ x[i + 1 :])
                val = rhs / diag
                val_ok = bool(np.all(np.isfinite(val)))
                if val_ok and reject_sub:
                    abs_v = np.abs(val)
                    suspect = ((abs_v > 0.0) & (abs_v <= _DBL_MIN)) | (
                        (abs_v == 0.0) & (rhs != 0.0)
                    )
                    if bool(np.any(suspect)):
                        val_ok = False
            if not val_ok:
                use_balanced = True

        if use_balanced:
            row_vec = U_arr[i, i + 1 :]
            if is_1d:
                val = _solve_triangular_entry_balanced(
                    row_vec,
                    x[i + 1 :],
                    float(b_arr[i]),
                    diag,
                    False,
                    i,
                    "Backward",
                    reject_subnormal_loss=reject_sub,
                )
            else:
                k_cols = b_arr.shape[1]
                val_arr = np.empty(k_cols, dtype=np.float64)
                for c in range(k_cols):
                    val_arr[c] = _solve_triangular_entry_balanced(
                        row_vec,
                        x[i + 1 :, c],
                        float(b_arr[i, c]),
                        diag,
                        False,
                        i,
                        "Backward",
                        reject_subnormal_loss=reject_sub,
                    )
                val = val_arr

        x[i] = val
        if not x_extreme:
            if is_1d:
                fv = float(val)
                if fv != 0.0 and (abs(fv) < _SAFE_MIN or abs(fv) > _SAFE_MAX):
                    x_extreme = True
            elif _is_array_extreme(val):
                x_extreme = True

    return x


def _validate_factorization(factorization: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Validate an :class:`LUFactorization` in ``O(n^2)`` time without re-multiplying LU."""
    if not isinstance(factorization, LUFactorization):
        raise TypeError(
            f"factorization must be an LUFactorization instance, "
            f"got {type(factorization).__name__}."
        )

    L_arr = validate_square_matrix(factorization.L, "factorization.L")
    U_arr = validate_square_matrix(factorization.U, "factorization.U")
    n = L_arr.shape[0]
    if U_arr.shape != (n, n):
        raise NumerionValidationError(
            f"factorization.L shape {L_arr.shape} does not match factorization.U shape "
            f"{U_arr.shape}."
        )

    if bool(np.any(np.triu(L_arr, k=1) != 0.0)):
        raise NumerionValidationError("factorization.L must be lower triangular.")
    if not bool(np.all(np.diag(L_arr) == 1.0)):
        raise NumerionValidationError("factorization.L must have a unit diagonal (all 1.0).")
    if bool(np.any(np.tril(U_arr, k=-1) != 0.0)):
        raise NumerionValidationError("factorization.U must be upper triangular.")

    raw_pivots = factorization.pivots
    if not isinstance(raw_pivots, np.ndarray):
        raise TypeError(
            f"factorization.pivots must be a NumPy integer array, got {type(raw_pivots).__name__}."
        )
    if raw_pivots.dtype.kind not in {"i", "u"}:
        raise TypeError(
            f"factorization.pivots must have an integer dtype, got {raw_pivots.dtype!r}."
        )
    if raw_pivots.ndim != 1 or raw_pivots.shape[0] != n:
        raise NumerionValidationError(
            f"factorization.pivots must be 1D of length {n}, got shape {raw_pivots.shape}."
        )
    with np.errstate(all="ignore"):
        pivots = np.array(raw_pivots, dtype=np.int64, copy=True)
    if not bool(np.array_equal(np.sort(pivots), np.arange(n, dtype=np.int64))):
        raise NumerionValidationError(f"factorization.pivots must be a permutation of 0..{n - 1}.")

    swap_count = factorization.swap_count
    if isinstance(swap_count, bool) or not isinstance(swap_count, int):
        raise TypeError(
            f"factorization.swap_count must be an int, got {type(swap_count).__name__}."
        )
    if swap_count < 0:
        raise NumerionValidationError(
            f"factorization.swap_count must be non-negative, got {swap_count}."
        )

    validate_non_negative_tol(factorization.matrix_inf_norm, "factorization.matrix_inf_norm")
    validate_non_negative_tol(factorization.min_abs_pivot, "factorization.min_abs_pivot")
    validate_bool_flag(factorization.near_singular, "factorization.near_singular")

    return pivots, L_arr, U_arr, swap_count


def lu_solve(
    factorization: LUFactorization,
    b: Any,
    *,
    A: Any | None = None,
) -> LinearSolveResult:
    """Solve ``A x = b`` using a precomputed :class:`LUFactorization`.

    Always returns :class:`LinearSolveResult` (Architecture Decision D-06).
    When ``A`` is provided, computes ``residual``, ``residual_inf_norm``, and
    ``normalized_backward_error``; when ``A is None``, those diagnostic fields
    are ``None``.
    """
    pivots, L_arr, U_arr, swap_count = _validate_factorization(factorization)
    n = L_arr.shape[0]
    b_arr, is_1d = validate_rhs(b, n, "b")

    A_arr: np.ndarray | None = None
    if A is not None:
        A_arr = validate_square_matrix(A, "A")
        if A_arr.shape != (n, n):
            raise NumerionValidationError(
                f"A shape {A_arr.shape} must match factorization order ({n}, {n})."
            )

    pb = b_arr[pivots]
    y = _forward_substitute_impl(L_arr, pb, is_1d, True, stage_intermediate=True)
    x = backward_substitute(U_arr, y)

    res: np.ndarray | None = None
    res_inf_norm: float | np.ndarray | None = None
    nbe: float | np.ndarray | None = None

    if A_arr is not None:
        res_arr = residual(A_arr, x, b_arr)
        with np.errstate(all="ignore"):
            if is_1d:
                res_inf_norm = float(np.max(np.abs(res_arr)))
            else:
                res_inf_norm = make_readonly(np.max(np.abs(res_arr), axis=0).astype(np.float64))
        nbe_val = normalized_backward_error(A_arr, x, b_arr)
        nbe = make_readonly(nbe_val) if isinstance(nbe_val, np.ndarray) else nbe_val
        res = make_readonly(res_arr)

    return LinearSolveResult(
        solution=make_readonly(x),
        residual=res,
        residual_inf_norm=res_inf_norm,
        normalized_backward_error=nbe,
        swap_count=swap_count,
    )


def gaussian_solve(
    A: Any,
    b: Any,
    *,
    singular_tol: float = 0.0,
) -> LinearSolveResult:
    """Solve ``A x = b`` via partial-pivoting LU factorization and triangular substitution.

    Supports 1D ``(n,)`` and 2D ``(n, k)`` (``k >= 1``) right-hand sides and
    always populates residual and normalized backward-error diagnostics.
    """
    A_arr = validate_square_matrix(A, "A")
    n = A_arr.shape[0]
    b_arr, _ = validate_rhs(b, n, "b")
    tol = validate_non_negative_tol(singular_tol, "singular_tol")

    factorization = lu_factor(A_arr, singular_tol=tol)
    return lu_solve(factorization, b_arr, A=A_arr)
