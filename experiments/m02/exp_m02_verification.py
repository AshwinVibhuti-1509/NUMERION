"""Reproducible M02 / M02-R1 numerical verification experiments (E-M02-01 through E-M02-07).

Experiments:
- E-M02-01: Partial pivoting vs unpivoted elimination catastrophe
- E-M02-02: LU factorization reuse across multiple right-hand sides
- E-M02-03: Hilbert matrix conditioning vs exact stored-system forward error,
            RHS-rounding drift, exact rational residual, and verified
            forward-error bound (NU-D032A)
- E-M02-04: Wilkinson matrix full-stage pivot growth vs final-U growth ratio and
            ordinary random matrix growth comparison (NU-D032B)
- E-M02-05: Barycentric exact polynomial recovery across degrees
- E-M02-06: Runge phenomenon (equidistant vs Chebyshev nodes)
- E-M02-07: Extreme numerical representation and M02-R1 safeguards
            (overflow-safe backward error, NU-D026 subnormal/zero multiplier
            rejection, NU-D027 subnormal triangular recovery, NU-D028 identity
            polynomial recovery, NU-D029 batch independence, signed-zero
            duplicate rejection)
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from numerion import (
    BarycentricInterpolator,
    NumerionNumericalError,
    NumerionValidationError,
    backward_substitute,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
    normalized_backward_error,
)


def _exact_rational_solve_and_inv(H: np.ndarray, b: np.ndarray) -> tuple[list[Fraction], float]:
    """Solve stored binary64 system ``H x = b`` and compute exact ``kappa_inf(H)`` in Q.

    Uses exact Python ``Fraction`` Gauss-Jordan elimination on the exact binary64
    entries of ``H`` and ``b`` so that the stored-system reference solution and
    infinity-norm condition number have zero floating-point rounding error.
    """
    n = H.shape[0]
    aug: list[list[Fraction]] = []
    for i in range(n):
        row = [Fraction(float(H[i, j])) for j in range(n)]
        row.append(Fraction(float(b[i])))
        row.extend(Fraction(1 if i == j else 0) for j in range(n))
        aug.append(row)

    for k in range(n):
        piv = max(range(k, n), key=lambda r: abs(aug[r][k]))
        if piv != k:
            aug[k], aug[piv] = aug[piv], aug[k]
        pv = aug[k][k]
        aug[k] = [v / pv for v in aug[k]]
        for r in range(n):
            if r == k:
                continue
            factor = aug[r][k]
            if factor != 0:
                aug[r] = [aug[r][c] - factor * aug[k][c] for c in range(2 * n + 1)]

    x_exact = [aug[i][n] for i in range(n)]
    h_inf = max(sum(abs(Fraction(float(H[i, j]))) for j in range(n)) for i in range(n))
    h_inv_inf = max(sum(abs(aug[i][n + 1 + j]) for j in range(n)) for i in range(n))
    kappa_inf_exact = float(h_inf * h_inv_inf)
    return x_exact, kappa_inf_exact


def _instrumented_full_stage_growth(A: np.ndarray) -> tuple[float, float]:
    """Measure both full-stage pivot growth and final-U growth ratio for partial-pivoting LU.

    Full-stage growth factor: ``max_{k, i, j} |U^(k)_{ij}| / max_{i, j} |A_{ij}|``.
    Final-U growth ratio: ``max_{i, j} |U_{ij}| / max_{i, j} |A_{ij}|``.
    """
    n = A.shape[0]
    U = A.astype(np.float64, copy=True)
    max_a = float(np.max(np.abs(U)))
    max_stage = max_a
    for k in range(n):
        rel = int(np.argmax(np.abs(U[k:, k])))
        piv = k + rel
        if piv != k:
            tmp = U[k, :].copy()
            U[k, :] = U[piv, :]
            U[piv, :] = tmp
        if k + 1 < n:
            mult = U[k + 1 :, k] / U[k, k]
            U[k + 1 :, k] = 0.0
            U[k + 1 :, k + 1 :] -= np.outer(mult, U[k, k + 1 :])
            stage_cur = float(np.max(np.abs(U[k + 1 :, k + 1 :])))
            if stage_cur > max_stage:
                max_stage = stage_cur
    final_u_max = float(np.max(np.abs(U)))
    return max_stage / max_a, final_u_max / max_a


def run_all_experiments() -> dict[str, object]:
    results: dict[str, object] = {}

    # E-M02-01: Partial pivoting necessity
    eps = 1e-16
    A_piv = np.array([[eps, 1.0], [1.0, 1.0]], dtype=np.float64)
    b_piv = np.array([1.0, 2.0], dtype=np.float64)
    res_piv = gaussian_solve(A_piv, b_piv)
    m_unpiv = 1.0 / eps
    u22_unpiv = 1.0 - m_unpiv * 1.0
    x2_unpiv = (2.0 - m_unpiv * 1.0) / u22_unpiv
    x1_unpiv = (1.0 - x2_unpiv) / eps
    results["E-M02-01"] = {
        "pivoted_solution": res_piv.solution.tolist(),
        "pivoted_swap_count": res_piv.swap_count,
        "pivoted_nbe": float(res_piv.normalized_backward_error),  # type: ignore[arg-type]
        "unpivoted_solution": [x1_unpiv, x2_unpiv],
        "exact_approx": [1.0, 1.0],
    }

    # E-M02-02: LU reuse consistency
    rng = np.random.default_rng(20260420)
    A_reuse = rng.standard_normal((16, 16))
    B_reuse = rng.standard_normal((16, 5))
    fac = lu_factor(A_reuse)
    res_batch = lu_solve(fac, B_reuse, A=A_reuse)
    max_col_diff = 0.0
    for col in range(5):
        r_single = lu_solve(fac, B_reuse[:, col], A=A_reuse)
        max_col_diff = max(
            max_col_diff, float(np.max(np.abs(res_batch.solution[:, col] - r_single.solution)))
        )
    results["E-M02-02"] = {
        "matrix_order": 16,
        "rhs_count": 5,
        "max_batch_vs_single_diff": max_col_diff,
        "max_nbe": float(np.max(res_batch.normalized_backward_error)),  # type: ignore[arg-type]
    }

    # E-M02-03: Hilbert conditioning vs exact stored-system reference (NU-D032A)
    hilbert_rows = []
    for n in (4, 6, 8, 10, 12):
        H = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)], dtype=np.float64)
        x_intended = np.ones(n, dtype=np.float64)
        b = H @ x_intended
        res_h = gaussian_solve(H, b)

        x_exact_stored, kappa_inf_exact = _exact_rational_solve_and_inv(H, b)
        x_exact_norm = max(abs(v) for v in x_exact_stored)
        fwd_err_stored = max(
            abs(Fraction(float(res_h.solution[i])) - x_exact_stored[i]) for i in range(n)
        )
        fwd_rel_stored = float(fwd_err_stored / x_exact_norm)
        fwd_rel_intended = float(np.max(np.abs(res_h.solution - x_intended)))
        rhs_rounding_drift = float(max(abs(x_exact_stored[i] - Fraction(1)) for i in range(n)))

        exact_r_inf = max(
            abs(
                Fraction(float(b[i]))
                - sum(
                    Fraction(float(H[i, j])) * Fraction(float(res_h.solution[j])) for j in range(n)
                )
            )
            for i in range(n)
        )
        b_inf = max(abs(Fraction(float(b[i]))) for i in range(n))
        exact_rel_res = float(exact_r_inf / b_inf)
        bound_exact = kappa_inf_exact * exact_rel_res

        hilbert_rows.append(
            {
                "n": n,
                "kappa_inf_exact_stored": kappa_inf_exact,
                "nbe_float64": float(res_h.normalized_backward_error),  # type: ignore[arg-type]
                "exact_rel_res": exact_rel_res,
                "fwd_rel_error_vs_exact_stored": fwd_rel_stored,
                "fwd_rel_error_vs_intended_ones": fwd_rel_intended,
                "rhs_rounding_drift_vs_ones": rhs_rounding_drift,
                "bound_kappa_exact_rel_res": bound_exact,
                "bound_holds_exact_stored": bool(fwd_rel_stored <= bound_exact),
            }
        )
    results["E-M02-03"] = hilbert_rows

    # E-M02-04: Wilkinson full-stage pivot growth vs ordinary random matrices (NU-D032B)
    wilk_rows = []
    for n in (8, 16, 32, 48):
        W = np.eye(n, dtype=np.float64) - np.tril(np.ones((n, n), dtype=np.float64), k=-1)
        W[:, -1] = 1.0
        fac_w = lu_factor(W)
        full_growth, final_u_ratio = _instrumented_full_stage_growth(W)
        prod_final_u_ratio = float(np.max(np.abs(fac_w.U)) / np.max(np.abs(W)))
        wilk_rows.append(
            {
                "family": "wilkinson",
                "n": n,
                "full_stage_growth_factor": full_growth,
                "final_u_growth_ratio": prod_final_u_ratio,
                "instrumented_final_u_match": math.isclose(
                    final_u_ratio, prod_final_u_ratio, rel_tol=0.0, abs_tol=0.0
                ),
                "theoretical_2_pow_n_minus_1": float(2 ** (n - 1)),
                "ratio_to_theoretical": full_growth / float(2 ** (n - 1)),
            }
        )
    rng_g = np.random.default_rng(20260421)
    for n in (16, 32, 48):
        G = rng_g.standard_normal((n, n))
        fac_g = lu_factor(G)
        full_growth, _ = _instrumented_full_stage_growth(G)
        final_u_ratio = float(np.max(np.abs(fac_g.U)) / np.max(np.abs(G)))
        wilk_rows.append(
            {
                "family": "gaussian_random",
                "n": n,
                "full_stage_growth_factor": full_growth,
                "final_u_growth_ratio": final_u_ratio,
                "theoretical_2_pow_n_minus_1": float(2 ** (n - 1)),
            }
        )
    results["E-M02-04"] = wilk_rows

    # E-M02-05: Exact polynomial recovery
    poly_rows = []
    for deg in (0, 1, 3, 7, 12):
        n = deg + 1
        k = np.arange(n)
        nodes = np.cos((2 * k + 1) * np.pi / (2 * n)) if n > 1 else np.array([0.0])
        coeffs = np.array([(-1) ** j / (j + 1) for j in range(n)], dtype=np.float64)

        def eval_poly(x: np.ndarray, c: np.ndarray = coeffs) -> np.ndarray:
            acc = np.zeros_like(x, dtype=np.float64)
            for coef in reversed(c):
                acc = acc * x + coef
            return acc

        interp = BarycentricInterpolator(nodes, eval_poly(nodes))
        qs = np.linspace(interp.domain[0], interp.domain[1], 101)
        max_err = float(np.max(np.abs(interp(qs) - eval_poly(qs))))
        poly_rows.append({"degree": deg, "nodes": n, "max_abs_error": max_err})
    results["E-M02-05"] = poly_rows

    # E-M02-06: Runge phenomenon (equidistant vs Chebyshev)
    runge_rows = []
    qs_eval = np.linspace(-0.98, 0.98, 401)
    y_true = 1.0 / (1.0 + 25.0 * qs_eval**2)
    for n in (5, 11, 21, 41):
        eq_nodes = np.linspace(-1.0, 1.0, n)
        eq_interp = BarycentricInterpolator(eq_nodes, 1.0 / (1.0 + 25.0 * eq_nodes**2))
        eq_err = float(np.max(np.abs(eq_interp(qs_eval) - y_true)))

        k = np.arange(n)
        ch_nodes = np.cos((2 * k + 1) * np.pi / (2 * n))
        ch_interp = BarycentricInterpolator(ch_nodes, 1.0 / (1.0 + 25.0 * ch_nodes**2))
        qs_ch = np.linspace(ch_interp.domain[0], ch_interp.domain[1], 401)
        ch_err = float(np.max(np.abs(ch_interp(qs_ch) - 1.0 / (1.0 + 25.0 * qs_ch**2))))
        runge_rows.append({"n": n, "equidistant_max_err": eq_err, "chebyshev_max_err": ch_err})
    results["E-M02-06"] = runge_rows

    # E-M02-07: Extreme numerical representation & M02-R1 safeguards
    A_ext = np.array([[1e308, 0.0], [0.0, 1e-308]])
    nbe_ext = float(
        normalized_backward_error(A_ext, np.array([1e-308, 1e308]), np.array([2.0, 2.0]))
    )
    nu_d026_a_caught = False
    try:
        lu_factor([[1e300, 0.0], [1e-300, 1e-300]])
    except NumerionNumericalError:
        nu_d026_a_caught = True
    nu_d026_b_caught = False
    try:
        lu_factor([[1e308, 0.0], [1e-15, 1e-15]])
    except NumerionNumericalError:
        nu_d026_b_caught = True
    u = math.ulp(0.0)
    nu_d027_back = backward_substitute([[u, u], [0.0, 1.0]], [0.0, 0.5]).tolist()
    nu_d027_fwd = forward_substitute([[1.0, 0.0], [u, u]], [0.5, 0.0]).tolist()
    nu_d028_val = float(BarycentricInterpolator([0.0, 1e308], [0.0, 1e308])(1e-100))
    p_d029 = BarycentricInterpolator([-1e308, 0.0, 1e-14, 1e308], [0.0, 0.0, 1.0, 0.0])
    nu_d029_match = bool(
        p_d029([1e-18, 1e308])[0] == p_d029(1e-18) and p_d029([1e-16, 1e308])[0] == p_d029(1e-16)
    )
    signed_zero_caught = False
    try:
        BarycentricInterpolator([-0.0, 0.0], [1.0, 2.0])
    except NumerionValidationError:
        signed_zero_caught = True
    interp_near = BarycentricInterpolator([0.0, 1.0, 2.0], [1.0, 2.0, 5.0])
    subnormal_val = float(interp_near(1e-320))
    results["E-M02-07"] = {
        "extreme_nbe": nbe_ext,
        "extreme_nbe_finite": math.isfinite(nbe_ext),
        "nu_d026_a_rejected": nu_d026_a_caught,
        "nu_d026_b_rejected": nu_d026_b_caught,
        "nu_d027_backward_recovered": nu_d027_back,
        "nu_d027_forward_recovered": nu_d027_fwd,
        "nu_d028_identity_at_1e_100": nu_d028_val,
        "nu_d029_batch_matches_scalar_exact": nu_d029_match,
        "signed_zero_duplicate_rejected": signed_zero_caught,
        "subnormal_near_node_val": subnormal_val,
        "subnormal_near_node_finite": math.isfinite(subnormal_val),
    }

    return results


def main() -> None:
    results = run_all_experiments()
    print(json.dumps(results, indent=2))
    out_path = Path(__file__).resolve().parent / "m02_experiments_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
