"""Barycentric Lagrange polynomial interpolation (M02).

Provides:
- :class:`BarycentricInterpolator`

Implements the second (true) barycentric Lagrange interpolation formula
discussed in Berrut and Trefethen (2004). Following Higham (2004), the modified
Lagrange (first barycentric) formula is backward stable under the relevant
assumptions, whereas the second barycentric formula implemented here is forward
stable for node distributions with a small Lebesgue constant (such as Chebyshev
nodes) and is not universally backward stable.

Key numerical safeguards:
- Capacity scaling ``C = 4 / (x_max - x_min)`` for direct weight products,
  with automatic fallback to pairwise overflow-guarded log-sign weight
  construction so large node counts and extreme domains avoid intermediate
  overflow/underflow without globally rescaling nodes into subnormal collapse.
- Exact node-hit shortcut operating on original validated binary64 coordinates
  before any rescaling, returning ``values[j]`` directly without division by
  zero or scaled-coordinate false hits (NU-D029).
- Per-row fast-path qualification with a per-query exponent-balanced evaluator
  that separately accumulates numerator and denominator in binary exponent
  space, preserving batch-query independence and preventing consequential term
  loss on extreme node/value ratios (NU-D028, NU-D029).
- Bounded-memory chunked batch evaluation preserving query array shape.
- Opt-in extrapolation (``allow_extrapolation=False`` by default, D-04).
"""

from __future__ import annotations

import math
import numbers
import sys
from typing import Any

import numpy as np

from numerion._array_validation import (
    make_readonly,
    validate_bool_flag,
    validate_max_nodes,
    validate_real_array,
)
from numerion.exceptions import NumerionNumericalError, NumerionValidationError

__all__ = ["BarycentricInterpolator"]

# Target element count per evaluation chunk (chunk_rows * n <= _CHUNK_ELEMENTS)
_CHUNK_ELEMENTS = 65_536
_DBL_MIN = float(sys.float_info.min)
_SAFE_MIN = 1e-140
_SAFE_MAX = 1e140
_LN2 = math.log(2.0)


def _sum_scaled_terms(terms: list[tuple[float, int]]) -> tuple[float, int]:
    """Sum ``sum_k m_k * 2**e_k`` in binary exponent space without spurious underflow/overflow."""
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


def _compute_barycentric_weights(nodes: np.ndarray, d_min: float, d_max: float) -> np.ndarray:
    """Compute barycentric weights ``w_j = 1 / prod_{k != j} (x_j - x_k)`` up to a positive scale.

    Uses capacity scaling ``C = 4 / (d_max - d_min)`` for moderate spans and
    automatically switches to pairwise overflow-guarded log-sign weight
    construction when direct products would overflow, underflow, or lose
    dynamic range.
    """
    n = nodes.shape[0]
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    with np.errstate(all="ignore"):
        span = float(d_max - d_min)

    # Attempt direct capacity-scaled product when span and C are well-behaved
    if math.isfinite(span) and span > 0.0:
        with np.errstate(all="ignore"):
            capacity = 4.0 / span
        if math.isfinite(capacity) and capacity > 0.0 and n <= 64:
            direct_ok = True
            w_direct = np.empty(n, dtype=np.float64)
            with np.errstate(all="ignore"):
                for j in range(n):
                    diffs = nodes[j] - nodes
                    diffs[j] = 1.0
                    scaled = capacity * diffs
                    scaled[j] = 1.0
                    prod = float(np.prod(scaled))
                    if (
                        not math.isfinite(prod)
                        or prod == 0.0
                        or abs(prod) < 1e-250
                        or abs(prod) > 1e250
                    ):
                        direct_ok = False
                        break
                    w_direct[j] = 1.0 / prod
                if (
                    direct_ok
                    and bool(np.all(np.isfinite(w_direct)))
                    and bool(np.all(np.abs(w_direct) >= _DBL_MIN))
                ):
                    return w_direct

    # Overflow/underflow-safe pairwise log-sign construction for arbitrary n and extreme spans.
    # Avoids global node rescaling so closely spaced small nodes (e.g. 0.0 and 1e-14)
    # do not collapse into subnormals when coexisting with +-1e308 nodes.
    log_inv = np.empty(n, dtype=np.float64)
    signs = np.empty(n, dtype=np.float64)

    with np.errstate(all="ignore"):
        for j in range(n):
            xj = float(nodes[j])
            diffs = xj - nodes
            # Count strictly negative differences (x_j < x_k) directly on unscaled nodes
            neg_count = int(np.count_nonzero(xj < nodes))
            signs[j] = -1.0 if (neg_count & 1) else 1.0

            abs_diffs = np.abs(diffs)
            abs_diffs[j] = 1.0
            overflow_mask = ~np.isfinite(abs_diffs)
            if bool(np.any(overflow_mask)):
                # Pairwise exact half-scaling avoids overflow for |x_j - x_k| > DBL_MAX
                half_abs = np.abs(0.5 * xj - 0.5 * nodes[overflow_mask])
                if bool(np.any(half_abs == 0.0)) or not bool(np.all(np.isfinite(half_abs))):
                    raise NumerionNumericalError(
                        "Barycentric node differences overflowed or collapsed "
                        "during weight construction."
                    )
                log_terms = np.empty(n, dtype=np.float64)
                log_terms[overflow_mask] = np.log(half_abs) + _LN2
                finite_mask = ~overflow_mask
                if bool(np.any(abs_diffs[finite_mask] == 0.0)):
                    raise NumerionNumericalError(
                        "Duplicate or indistinguishable nodes encountered "
                        "during weight construction."
                    )
                log_terms[finite_mask] = np.log(abs_diffs[finite_mask])
                log_terms[j] = 0.0
                log_inv[j] = -float(np.sum(log_terms))
            else:
                if bool(np.any(abs_diffs == 0.0)):
                    raise NumerionNumericalError(
                        "Duplicate or indistinguishable nodes encountered "
                        "during weight construction."
                    )
                log_inv[j] = -float(np.sum(np.log(abs_diffs)))

        # Midpoint shift maximizes available IEEE-754 float64 dynamic range (~10^616)
        shift = 0.5 * (float(np.max(log_inv)) + float(np.min(log_inv)))
        shifted = log_inv - shift
        mags = np.exp(shifted)
        weights = signs * mags
        all_finite = bool(np.all(np.isfinite(weights)))
        all_normal = bool(np.all(np.abs(weights) >= _DBL_MIN))

    if not all_finite or not all_normal:
        raise NumerionNumericalError(
            "Barycentric weights exceed normal float64 dynamic range for the supplied node "
            "distribution."
        )
    return weights


def _eval_single_balanced(
    x_val: float,
    nodes: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Evaluate the second barycentric formula for one non-hit query in binary exponent space.

    Separately accumulates numerator ``sum_j (w_j / (x - x_j)) * f_j`` and
    denominator ``sum_j (w_j / (x - x_j))`` in binary exponent space so that
    extreme node/value scales (e.g. ``nodes=[0, 1e308]``, ``values=[0, 1e308]``,
    ``x=1e-100``) do not lose consequential terms (NU-D028) and unrelated
    queries in a batch never influence each other (NU-D029).
    """
    n = nodes.shape[0]
    num_terms: list[tuple[float, int]] = []
    den_terms: list[tuple[float, int]] = []

    for j in range(n):
        xj = float(nodes[j])
        diff = x_val - xj
        if math.isfinite(diff):
            m_d, e_d = math.frexp(diff)
        else:
            # Opposite-sign extreme operands: half-scaling is exact for normal floats
            half_diff = 0.5 * x_val - 0.5 * xj
            if not math.isfinite(half_diff) or half_diff == 0.0:
                raise NumerionNumericalError(
                    "Barycentric query-node difference could not be represented in float64."
                )
            m_d, e_d = math.frexp(half_diff)
            e_d += 1

        m_w, e_w = math.frexp(float(weights[j]))
        m_t, e_t_adj = math.frexp(m_w / m_d)
        e_t = e_w - e_d + e_t_adj
        den_terms.append((m_t, e_t))

        fj = float(values[j])
        if fj != 0.0:
            m_f, e_f = math.frexp(fj)
            m_u, e_u_adj = math.frexp(m_t * m_f)
            e_u = e_t + e_f + e_u_adj
            num_terms.append((m_u, e_u))

    s_den, e_den = _sum_scaled_terms(den_terms)
    if s_den == 0.0:
        raise NumerionNumericalError("Barycentric denominator cancelled to zero.")

    s_num, e_num = _sum_scaled_terms(num_terms)
    if s_num == 0.0:
        return 0.0

    m_sn, e_sn = math.frexp(s_num)
    m_sd, e_sd = math.frexp(s_den)
    try:
        val = math.ldexp(m_sn / m_sd, (e_num + e_sn) - (e_den + e_sd))
    except OverflowError as exc:
        raise NumerionNumericalError("Barycentric evaluation overflowed float64.") from exc
    if not math.isfinite(val):
        raise NumerionNumericalError("Barycentric evaluation produced a non-finite result.")
    return val


class BarycentricInterpolator:
    """Second-form barycentric Lagrange polynomial interpolator.

    Parameters
    ----------
    nodes:
        1D sequence or array of distinct finite real interpolation nodes
        (length ``1 <= n <= max_nodes``). Input order is preserved.
    values:
        1D sequence or array of finite real function values matching ``nodes``.
    allow_extrapolation:
        If ``False`` (default, Architecture Decision D-04), querying outside
        ``[min(nodes), max(nodes)]`` raises :class:`NumerionValidationError`.
    max_nodes:
        Maximum permitted number of nodes (default ``1000``, D-04).
    """

    def __init__(
        self,
        nodes: Any,
        values: Any,
        *,
        allow_extrapolation: bool = False,
        max_nodes: int = 1000,
    ) -> None:
        allow_ext = validate_bool_flag(allow_extrapolation, "allow_extrapolation")
        limit = validate_max_nodes(max_nodes, "max_nodes")

        nodes_arr = validate_real_array(nodes, "nodes", allowed_ndims=(1,), allow_empty=False)
        values_arr = validate_real_array(values, "values", allowed_ndims=(1,), allow_empty=False)

        n = nodes_arr.shape[0]
        if values_arr.shape[0] != n:
            raise NumerionValidationError(
                f"nodes and values must have the same length, got {n} and {values_arr.shape[0]}."
            )
        if n > limit:
            raise NumerionValidationError(f"Number of nodes ({n}) exceeds max_nodes={limit}.")

        # Duplicate detection AFTER float64 conversion using exact equality (never overflows)
        sorted_nodes = np.sort(nodes_arr)
        if n > 1 and bool(np.any(sorted_nodes[:-1] == sorted_nodes[1:])):
            raise NumerionValidationError(
                "nodes must be strictly distinct after float64 conversion."
            )

        d_min = float(sorted_nodes[0])
        d_max = float(sorted_nodes[-1])
        weights_arr = _compute_barycentric_weights(nodes_arr, d_min, d_max)

        # Precompute whether normalized weights & values qualify for the vectorized fast path
        with np.errstate(all="ignore"):
            abs_w = np.abs(weights_arr)
            w_max = float(np.max(abs_w))
            w_unit = weights_arr / w_max
            w_fast_ok = bool(np.all(np.isfinite(w_unit))) and bool(
                np.all(np.abs(w_unit) >= _SAFE_MIN)
            )
            abs_v = np.abs(values_arr)
            nz_v = abs_v > 0.0
            v_fast_ok = not bool(np.any(((abs_v < _SAFE_MIN) & nz_v) | (abs_v > _SAFE_MAX)))

        self._nodes: np.ndarray = make_readonly(nodes_arr)
        self._values: np.ndarray = make_readonly(values_arr)
        self._weights: np.ndarray = make_readonly(weights_arr)
        self._w_unit: np.ndarray | None = (
            make_readonly(w_unit) if (w_fast_ok and v_fast_ok) else None
        )
        self._domain: tuple[float, float] = (d_min, d_max)
        self._allow_extrapolation: bool = allow_ext

    @property
    def nodes(self) -> np.ndarray:
        """Read-only view of the interpolation nodes in their original input order."""
        return self._nodes

    @property
    def values(self) -> np.ndarray:
        """Read-only view of the interpolation values in their original input order."""
        return self._values

    @property
    def weights(self) -> np.ndarray:
        """Read-only view of the computed barycentric weights."""
        return self._weights

    @property
    def domain(self) -> tuple[float, float]:
        """Closed interpolation interval ``(min(nodes), max(nodes))``."""
        return self._domain

    def __call__(self, x: Any) -> float | np.ndarray:
        """Evaluate the interpolating polynomial at scalar or array-like query point(s) ``x``."""
        is_scalar = not isinstance(
            x, (bool, np.bool_, complex, np.complexfloating, np.ndarray)
        ) and isinstance(x, (int, float, numbers.Real, np.integer, np.floating))

        x_arr = validate_real_array(x, "x", allow_empty=False)
        d_min, d_max = self._domain

        if not self._allow_extrapolation:
            if bool(np.any((x_arr < d_min) | (x_arr > d_max))):
                raise NumerionValidationError(
                    f"Query point outside interpolation domain [{d_min!r}, {d_max!r}] "
                    "with allow_extrapolation=False."
                )

        n = self._nodes.shape[0]
        if n == 1:
            val0 = float(self._values[0])
            if is_scalar or x_arr.ndim == 0:
                return val0
            return np.full(x_arr.shape, val0, dtype=np.float64)

        orig_shape = x_arr.shape
        x_flat = x_arr.ravel()
        m = x_flat.shape[0]
        out = np.empty(m, dtype=np.float64)

        chunk_size = max(1, min(m, _CHUNK_ELEMENTS // n))
        w_unit = self._w_unit

        for start in range(0, m, chunk_size):
            end = min(start + chunk_size, m)
            x_chunk = x_flat[start:end]
            out_chunk = out[start:end]

            # NU-D029: Exact node detection ALWAYS operates on original unscaled coordinates.
            hit_mask = x_chunk[:, None] == self._nodes[None, :]
            any_hit = np.any(hit_mask, axis=1)

            if bool(np.any(any_hit)):
                hit_indices = np.argmax(hit_mask[any_hit], axis=1)
                out_chunk[any_hit] = self._values[hit_indices]

            non_hit_indices = np.flatnonzero(~any_hit)
            if non_hit_indices.size == 0:
                continue

            if w_unit is None:
                # Extreme weight or value scales: evaluate each non-hit query independently
                # in binary exponent space (guaranteed batch-independent).
                for idx in non_hit_indices:
                    out_chunk[idx] = _eval_single_balanced(
                        float(x_chunk[idx]), self._nodes, self._values, self._weights
                    )
                continue

            x_sub = x_chunk[non_hit_indices]
            with np.errstate(all="ignore"):
                diffs = x_sub[:, None] - self._nodes[None, :]
                abs_diffs = np.abs(diffs)
                row_finite = np.all(np.isfinite(diffs), axis=1)
                row_d_min = np.min(abs_diffs, axis=1, keepdims=True)
                inv_scaled = row_d_min / diffs
                # Per-row fast-path qualification: depends ONLY on row r, never on other rows!
                row_fast_ok = (
                    row_finite
                    & np.all(np.isfinite(inv_scaled), axis=1)
                    & np.all(np.abs(inv_scaled) >= _SAFE_MIN, axis=1)
                )

            if bool(np.any(row_fast_ok)):
                fast_local = np.flatnonzero(row_fast_ok)
                with np.errstate(all="ignore"):
                    terms = w_unit[None, :] * inv_scaled[fast_local]
                    row_t_max = np.max(np.abs(terms), axis=1, keepdims=True)
                    terms_norm = terms / row_t_max
                    num = terms_norm @ self._values
                    den = np.sum(terms_norm, axis=1)
                    vals = num / den
                    fast_valid = (
                        np.isfinite(vals)
                        & (row_t_max[:, 0] > 0.0)
                        & np.isfinite(row_t_max[:, 0])
                        & np.all(np.abs(terms) >= _DBL_MIN, axis=1)
                    )
                if bool(np.all(fast_valid)):
                    out_chunk[non_hit_indices[fast_local]] = vals
                else:
                    for v_idx, (pos, ok) in enumerate(zip(fast_local, fast_valid, strict=True)):
                        chunk_idx = int(non_hit_indices[pos])
                        if ok:
                            out_chunk[chunk_idx] = float(vals[v_idx])
                        else:
                            out_chunk[chunk_idx] = _eval_single_balanced(
                                float(x_chunk[chunk_idx]),
                                self._nodes,
                                self._values,
                                self._weights,
                            )

            if bool(np.any(~row_fast_ok)):
                for pos in np.flatnonzero(~row_fast_ok):
                    chunk_idx = int(non_hit_indices[pos])
                    out_chunk[chunk_idx] = _eval_single_balanced(
                        float(x_chunk[chunk_idx]), self._nodes, self._values, self._weights
                    )

        if is_scalar or orig_shape == ():
            return float(out[0])
        return out.reshape(orig_shape)
