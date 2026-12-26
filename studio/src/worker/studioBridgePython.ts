/**
 * Python bridge module executed inside the Pyodide Web Worker.
 * - Never executes arbitrary user Python (strict AST whitelist for math expressions).
 * - Invokes ONLY the real frozen `numerion` Python library loaded from the verified wheel.
 * - Enforces explicit resource limits and returns complete NUMERION diagnostics verbatim.
 */
export const STUDIO_BRIDGE_PYTHON = `
from __future__ import annotations

import ast
import json
import math
from typing import Any, Callable

import numpy as np

import numerion
from numerion import (
    BarycentricInterpolator,
    NonFiniteEvaluationError,
    NumerionError,
    NumerionNumericalError,
    NumerionValidationError,
    ODETerminationReason,
    SingularMatrixError,
    absolute_error,
    backward_substitute,
    bisect,
    estimate_convergence_order,
    euler,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
    newton,
    normalized_backward_error,
    relative_error,
    residual,
    rk2,
    rk4,
    secant,
    simpson,
    trapezoidal,
)

# ---------------------------------------------------------------------------
# Strict AST-based safe mathematical expression compiler (NO eval / NO exec)
# ---------------------------------------------------------------------------
_SAFE_FUNCS: dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "cosh": math.cosh,
    "sinh": math.sinh,
    "tanh": math.tanh,
    "atan": math.atan,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_MAX_AST_DEPTH = 14


def _validate_ast(node: ast.AST, depth: int = 0) -> None:
    if depth > _MAX_AST_DEPTH:
        raise ValueError("Expression AST depth exceeds safety limit.")
    if isinstance(node, ast.Expression):
        _validate_ast(node.body, depth + 1)
    elif isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
            raise ValueError("Only numeric constants are allowed.")
    elif isinstance(node, ast.Name):
        if node.id != "x" and node.id not in _SAFE_CONSTS:
            raise ValueError(f"Disallowed identifier: {node.id}")
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise ValueError("Disallowed unary operator.")
        _validate_ast(node.operand, depth + 1)
    elif isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            raise ValueError("Disallowed binary operator.")
        _validate_ast(node.left, depth + 1)
        _validate_ast(node.right, depth + 1)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("Only whitelisted 1-argument math functions are permitted.")
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Whitelisted math functions accept exactly one positional argument.")
        _validate_ast(node.args[0], depth + 1)
    else:
        raise ValueError(f"Disallowed expression syntax: {type(node).__name__}")


def _eval_node(node: ast.AST, x_val: float) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, x_val)
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return x_val if node.id == "x" else _SAFE_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_node(node.operand, x_val)
        return val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp):
        lval = _eval_node(node.left, x_val)
        rval = _eval_node(node.right, x_val)
        if isinstance(node.op, ast.Add):
            return lval + rval
        if isinstance(node.op, ast.Sub):
            return lval - rval
        if isinstance(node.op, ast.Mult):
            return lval * rval
        if isinstance(node.op, ast.Div):
            return lval / rval
        if isinstance(node.op, ast.Pow):
            if abs(rval) > 20.0:
                raise OverflowError("Exponent magnitude exceeds safe limit (20).")
            return lval ** rval
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        arg = _eval_node(node.args[0], x_val)
        return float(_SAFE_FUNCS[node.func.id](arg))
    raise ValueError("Unsupported AST node.")


def compile_safe_expr(expr: str) -> Callable[[float], float]:
    if not isinstance(expr, str) or not expr.strip() or len(expr.strip()) > 120:
        raise ValueError("Expression must be a non-empty string up to 120 characters.")
    tree = ast.parse(expr.strip(), mode="eval")
    _validate_ast(tree)

    def _fn(x: float) -> float:
        return _eval_node(tree, float(x))

    return _fn


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _err_dict(exc: Exception) -> dict[str, Any]:
    return {
        "errorType": type(exc).__name__,
        "message": str(exc),
        "module": type(exc).__module__,
    }


# ---------------------------------------------------------------------------
# Controlled Scientific Catalogues
# ---------------------------------------------------------------------------
ROOT_PRESETS: dict[str, dict[str, Any]] = {
    "sqrt2": {
        "expr": "x**2 - 2",
        "f": lambda x: x * x - 2.0,
        "df": lambda x: 2.0 * x,
    },
    "cos_minus_x": {
        "expr": "cos(x) - x",
        "f": lambda x: math.cos(x) - x,
        "df": lambda x: -math.sin(x) - 1.0,
    },
    "cubic_wilkinson": {
        "expr": "x**3 - x - 2",
        "f": lambda x: x**3 - x - 2.0,
        "df": lambda x: 3.0 * x * x - 1.0,
    },
    "exp_decay_cross": {
        "expr": "exp(-x) - 0.25",
        "f": lambda x: math.exp(-x) - 0.25,
        "df": lambda x: -math.exp(-x),
    },
}

QUAD_PRESETS: dict[str, dict[str, Any]] = {
    "sin_x": {
        "expr": "sin(x)",
        "f": math.sin,
        "exact": lambda a, b: -math.cos(b) + math.cos(a),
    },
    "exp_x": {
        "expr": "exp(x)",
        "f": math.exp,
        "exact": lambda a, b: math.exp(b) - math.exp(a),
    },
    "poly_cubic": {
        "expr": "x**3 - 2*x + 1",
        "f": lambda x: x**3 - 2.0 * x + 1.0,
        "exact": lambda a, b: (0.25 * b**4 - b**2 + b) - (0.25 * a**4 - a**2 + a),
    },
    "runge": {
        "expr": "1 / (1 + 25*x**2)",
        "f": lambda x: 1.0 / (1.0 + 25.0 * x * x),
        "exact": lambda a, b: 0.2 * (math.atan(5.0 * b) - math.atan(5.0 * a)),
    },
}


# ---------------------------------------------------------------------------
# Lab 01 — Root Finding
# ---------------------------------------------------------------------------
def run_roots_lab(req: dict[str, Any]) -> dict[str, Any]:
    preset_id = str(req.get("presetId", "sqrt2"))
    a = float(req["a"])
    b = float(req["b"])
    x0 = float(req["x0"])
    x1 = float(req["x1"])
    atol = float(req.get("atol", 1e-10))
    rtol = float(req.get("rtol", 1e-10))
    max_iter = int(req.get("maxIter", 60))
    if not (1 <= max_iter <= 500):
        raise ValueError("maxIter must be between 1 and 500.")

    derivative_approximated = False
    approx_df_f_evals = [0]
    if preset_id == "custom":
        expr = str(req.get("expression", "x**2 - 2"))
        f = compile_safe_expr(expr)
        df_expr = str(req.get("derivativeExpression", "")).strip()
        if df_expr:
            df = compile_safe_expr(df_expr)
        else:
            # Central finite-difference approximation only when custom derivative omitted.
            # Track additional f(x) calls inside the derivative wrapper separately from
            # numerion.roots.newton's library-reported function_evaluations.
            derivative_approximated = True

            def _approx_df(xv: float) -> float:
                approx_df_f_evals[0] += 2
                return (f(xv + 1e-7) - f(xv - 1e-7)) / 2e-7

            df = _approx_df
    else:
        preset = ROOT_PRESETS[preset_id]
        expr = preset["expr"]
        f = preset["f"]
        df = preset["df"]

    lo = min(a, b, x0, x1) - 0.5
    hi = max(a, b, x0, x1) + 0.5
    x_grid = np.linspace(lo, hi, 220).tolist()
    y_grid = []
    for xv in x_grid:
        try:
            yv = float(f(xv))
            y_grid.append(yv if math.isfinite(yv) else None)
        except Exception:
            y_grid.append(None)

    methods_out: list[dict[str, Any]] = []

    def _serialize_trace(trace_seq: Any, method_name: str) -> list[dict[str, Any]]:
        diag_kind = "candidate_enclosure" if method_name == "bisect" else "step_size"
        rows = []
        for entry in trace_seq or []:
            rows.append({
                "iteration": int(entry.iteration),
                "x": _clean_float(entry.x),
                "fx": _clean_float(entry.fx),
                "step_or_enclosure": _clean_float(entry.step_or_enclosure),
                "diagnostic_kind": diag_kind,
            })
        return rows

    for m_name in ("bisect", "newton", "secant"):
        try:
            if m_name == "bisect":
                res = bisect(f, a, b, atol=atol, rtol=rtol, max_iter=max_iter, record_trace=True)
            elif m_name == "newton":
                approx_df_f_evals[0] = 0
                res = newton(f, df, x0, atol=atol, rtol=rtol, max_iter=max_iter, record_trace=True)
            else:
                res = secant(f, x0, x1, atol=atol, rtol=rtol, max_iter=max_iter, record_trace=True)

            trace_rows = _serialize_trace(res.trace, m_name)
            bracket_out = None
            bracket_half_width_out = None
            candidate_enclosure_out = None
            last_step_out = None
            if m_name == "bisect":
                if getattr(res, "bracket", None) is not None:
                    bracket_out = [_clean_float(res.bracket[0]), _clean_float(res.bracket[1])]
                bracket_half_width_out = _clean_float(getattr(res, "bracket_half_width", None))
                candidate_enclosure_out = _clean_float(getattr(res, "candidate_enclosure", None))
            else:
                non_null_steps = [r["step_or_enclosure"] for r in trace_rows if r["step_or_enclosure"] is not None]
                last_step_out = non_null_steps[-1] if non_null_steps else None

            methods_out.append({
                "method": m_name,
                "ok": True,
                "root": _clean_float(res.root),
                "converged": bool(res.converged),
                "termination_reason": str(res.termination_reason.value if hasattr(res.termination_reason, "value") else res.termination_reason),
                "iterations": int(res.iterations),
                "function_evaluations": int(res.function_evaluations),
                "derivative_evaluations": int(getattr(res, "derivative_evaluations", 0) or 0),
                "derivative_approximated": bool(derivative_approximated) if m_name == "newton" else False,
                "derivative_approx_f_evals": int(approx_df_f_evals[0]) if (m_name == "newton" and derivative_approximated) else 0,
                "residual": _clean_float(getattr(res, "residual", None)),
                "bracket": bracket_out,
                "bracket_half_width": bracket_half_width_out,
                "candidate_enclosure": candidate_enclosure_out,
                "last_step": last_step_out,
                "trace": trace_rows,
            })
        except Exception as exc:
            methods_out.append({
                "method": m_name,
                "ok": False,
                "root": None,
                "converged": False,
                "termination_reason": "error",
                "iterations": 0,
                "function_evaluations": 0,
                "derivative_evaluations": 0,
                "derivative_approximated": bool(derivative_approximated) if m_name == "newton" else False,
                "derivative_approx_f_evals": int(approx_df_f_evals[0]) if (m_name == "newton" and derivative_approximated) else 0,
                "residual": None,
                "bracket": None,
                "bracket_half_width": None,
                "candidate_enclosure": None,
                "last_step": None,
                "trace": [],
                "error": _err_dict(exc),
            })

    return {
        "presetId": preset_id,
        "expression": expr,
        "xGrid": x_grid,
        "yGrid": y_grid,
        "methods": methods_out,
    }


# ---------------------------------------------------------------------------
# Lab 02 — Numerical Integration
# ---------------------------------------------------------------------------
def run_integration_lab(req: dict[str, Any]) -> dict[str, Any]:
    preset_id = str(req.get("presetId", "sin_x"))
    a = float(req["a"])
    b = float(req["b"])
    n = int(req["n"])
    if not (2 <= n <= 4000):
        raise ValueError("Subintervals n must be between 2 and 4000.")

    if preset_id == "custom":
        expr = str(req.get("expression", "sin(x)"))
        f = compile_safe_expr(expr)
        exact_val = None
    else:
        preset = QUAD_PRESETS[preset_id]
        expr = preset["expr"]
        f = preset["f"]
        exact_val = float(preset["exact"](a, b))

    x_fine = np.linspace(a, b, 240).tolist()
    y_fine = [_clean_float(f(xv)) for xv in x_fine]
    n_vis = min(n, 64)
    x_nodes = np.linspace(a, b, n_vis + 1).tolist()
    y_nodes = [_clean_float(f(xv)) for xv in x_nodes]

    methods_out: list[dict[str, Any]] = []
    for m_name, fn in (("trapezoidal", trapezoidal), ("simpson", simpson)):
        try:
            res = fn(f, a, b, n)
            ae = float(absolute_error(res.value, exact_val)) if exact_val is not None else None
            re = (
                float(relative_error(res.value, exact_val))
                if (exact_val is not None and abs(exact_val) > 1e-15)
                else None
            )
            methods_out.append({
                "method": m_name,
                "ok": True,
                "value": _clean_float(res.value),
                "subintervals": int(res.subintervals),
                "evaluations": int(res.function_evaluations),
                "abs_error": _clean_float(ae),
                "rel_error": _clean_float(re),
            })
        except Exception as exc:
            methods_out.append({
                "method": m_name,
                "ok": False,
                "value": None,
                "subintervals": n,
                "evaluations": 0,
                "abs_error": None,
                "rel_error": None,
                "error": _err_dict(exc),
            })

    ref_ns = [4, 8, 16, 32, 64, 128]
    refinement = []
    hs, t_errs, s_errs = [], [], []
    if exact_val is not None and a != b:
        for rn in ref_ns:
            h_val = abs(b - a) / rn
            te = float(absolute_error(trapezoidal(f, a, b, rn).value, exact_val))
            se = float(absolute_error(simpson(f, a, b, rn).value, exact_val))
            refinement.append({
                "n": rn,
                "h": h_val,
                "trap_err": _clean_float(te),
                "simp_err": _clean_float(se),
            })
            hs.append(h_val)
            t_errs.append(te)
            s_errs.append(se)

    trap_ord = []
    simp_ord = []
    if len(hs) >= 2 and all(e > 0 for e in t_errs):
        try:
            trap_ord = [float(v) for v in estimate_convergence_order(hs, t_errs)]
        except Exception:
            trap_ord = []
    if len(hs) >= 2 and all(e > 0 for e in s_errs):
        try:
            simp_ord = [float(v) for v in estimate_convergence_order(hs, s_errs)]
        except Exception:
            simp_ord = []

    return {
        "presetId": preset_id,
        "expression": expr,
        "a": a,
        "b": b,
        "n": n,
        "exactValue": _clean_float(exact_val),
        "xFine": x_fine,
        "yFine": y_fine,
        "xNodes": x_nodes,
        "yNodes": y_nodes,
        "methods": methods_out,
        "refinement": refinement,
        "trapOrder": trap_ord,
        "simpOrder": simp_ord,
    }


# ---------------------------------------------------------------------------
# Lab 03 — Linear Algebra
# ---------------------------------------------------------------------------
def run_linalg_lab(req: dict[str, Any]) -> dict[str, Any]:
    A = np.asarray(req["A"], dtype=np.float64)
    b = np.asarray(req["b"], dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not (2 <= A.shape[0] <= 12):
        raise ValueError("Matrix A must be square with dimension between 2 and 12.")
    n = int(A.shape[0])

    # Reference condition estimate (explicitly labeled as NumPy diagnostic, not NUMERION solver)
    try:
        cond_est = _clean_float(np.linalg.cond(A))
    except Exception:
        cond_est = None

    try:
        fac = lu_factor(A)
        y_fwd = forward_substitute(fac.L, b[fac.pivots])
        x_bwd = backward_substitute(fac.U, y_fwd)
        sol_lu = lu_solve(fac, b, A=A)
        sol_gs = gaussian_solve(A, b)
        res_v = residual(A, sol_lu.solution, b)
        bwd_e = float(normalized_backward_error(A, sol_lu.solution, b))

        # Reusable LU multi-RHS demonstration
        rhs_variants = [
            ("User RHS b", b),
            ("Scaled 2b", 2.0 * b),
            ("Unit e1", np.eye(n, dtype=np.float64)[0]),
        ]
        multi_demo = []
        for lbl, rv in rhs_variants:
            s_v = lu_solve(fac, rv, A=A)
            multi_demo.append({
                "label": lbl,
                "rhs": [float(v) for v in rv],
                "solution": [float(v) for v in s_v.solution],
                "residualInfNorm": float(s_v.residual_inf_norm),
                "normalizedBackwardError": float(s_v.normalized_backward_error),
            })

        return {
            "n": n,
            "A": A.tolist(),
            "b": b.tolist(),
            "luOk": True,
            "pivots": [int(p) for p in fac.pivots],
            "L": fac.L.tolist(),
            "U": fac.U.tolist(),
            "swapCount": int(fac.swap_count),
            "matrixInfNorm": float(fac.matrix_inf_norm),
            "minAbsPivot": float(fac.min_abs_pivot),
            "nearSingular": bool(fac.near_singular),
            "luSolution": [float(v) for v in sol_lu.solution],
            "gaussianSolution": [float(v) for v in sol_gs.solution],
            "forwardY": [float(v) for v in y_fwd],
            "backwardX": [float(v) for v in x_bwd],
            "residualVec": [float(v) for v in res_v],
            "residualInfNorm": float(np.max(np.abs(res_v))),
            "normalizedBackwardError": bwd_e,
            "condEstimate": cond_est,
            "multiRhsDemo": multi_demo,
        }
    except Exception as exc:
        return {
            "n": n,
            "A": A.tolist(),
            "b": b.tolist(),
            "luOk": False,
            "luError": _err_dict(exc),
            "condEstimate": cond_est,
        }


# ---------------------------------------------------------------------------
# Lab 04 — Interpolation
# ---------------------------------------------------------------------------
def _chebyshev_lobatto(a: float, b: float, n: int) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return np.sort(0.5 * (a + b) + 0.5 * (b - a) * np.cos(math.pi * k / (n - 1)))


def run_interpolation_lab(req: dict[str, Any]) -> dict[str, Any]:
    preset_id = str(req.get("presetId", "runge"))
    n_nodes = int(req.get("nNodes", 11))
    if not (2 <= n_nodes <= 35):
        raise ValueError("Node count must be between 2 and 35.")

    ref_fn: Callable[[np.ndarray], np.ndarray] | None = None
    if preset_id == "custom":
        xs = np.asarray(req["nodesX"], dtype=np.float64)
        ys = np.asarray(req["nodesY"], dtype=np.float64)
        if xs.size < 2 or xs.size > 35:
            raise ValueError("Custom node count must be between 2 and 35.")
    elif preset_id == "runge":
        ref_fn = lambda x: 1.0 / (1.0 + 25.0 * x * x)  # noqa: E731
        xs = np.linspace(-1.0, 1.0, n_nodes)
        ys = ref_fn(xs)
    elif preset_id == "smooth_sin":
        ref_fn = lambda x: np.sin(math.pi * x)  # noqa: E731
        xs = np.linspace(-1.0, 1.0, n_nodes)
        ys = ref_fn(xs)
    else:  # abs_v
        ref_fn = lambda x: np.abs(x)  # noqa: E731
        xs = np.linspace(-1.0, 1.0, n_nodes)
        ys = ref_fn(xs)

    interp = BarycentricInterpolator(xs, ys)
    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    x_eval = np.linspace(x_min, x_max, 241)
    y_interp = np.asarray(interp(x_eval), dtype=np.float64)
    y_ref = ref_fn(x_eval) if ref_fn is not None else None
    abs_err = np.abs(y_interp - y_ref) if y_ref is not None else None

    cheb_comp = None
    if ref_fn is not None:
        x_ch = _chebyshev_lobatto(x_min, x_max, n_nodes)
        y_ch = ref_fn(x_ch)
        interp_ch = BarycentricInterpolator(x_ch, y_ch)
        y_ch_eval = np.asarray(interp_ch(x_eval), dtype=np.float64)
        err_ch = np.abs(y_ch_eval - y_ref)
        cheb_comp = {
            "nodesX": x_ch.tolist(),
            "nodesY": y_ch.tolist(),
            "yInterp": y_ch_eval.tolist(),
            "absError": err_ch.tolist(),
            "maxError": float(np.max(err_ch)),
        }

    # Explicit extrapolation restriction check
    query_out = x_max + 0.25 * max(1.0, x_max - x_min)
    try:
        interp(query_out)
        extrap_test = {
            "queryX": query_out,
            "rejected": False,
            "errorType": "NONE",
            "message": "Unexpectedly allowed extrapolation.",
        }
    except Exception as exc:
        extrap_test = {
            "queryX": query_out,
            "rejected": True,
            "errorType": type(exc).__name__,
            "message": str(exc),
        }

    return {
        "presetId": preset_id,
        "nodesX": xs.tolist(),
        "nodesY": ys.tolist(),
        "xEval": x_eval.tolist(),
        "yInterp": y_interp.tolist(),
        "yRef": y_ref.tolist() if y_ref is not None else None,
        "absError": abs_err.tolist() if abs_err is not None else None,
        "maxError": float(np.max(abs_err)) if abs_err is not None else None,
        "chebyshevComparison": cheb_comp,
        "extrapolationTest": extrap_test,
    }


# ---------------------------------------------------------------------------
# Lab 05 — Differential Equations
# ---------------------------------------------------------------------------
def run_ode_lab(req: dict[str, Any]) -> dict[str, Any]:
    preset_id = str(req.get("presetId", "harmonic"))
    n_steps = int(req.get("nSteps", 80))
    t_end = float(req.get("tEnd", 6.283185307179586))
    if not (1 <= n_steps <= 4000):
        raise ValueError("nSteps must be between 1 and 4000.")

    t0 = 0.0
    exact_fn = None
    if preset_id == "decay":
        lam = float(req.get("paramA", 1.5))
        y0: Any = 1.0
        dim = 1
        labels = ["y(t)"]
        f = lambda _t, y: -lam * y  # noqa: E731
        exact_fn = lambda ts: [[math.exp(-lam * tv) for tv in ts]]  # noqa: E731
    elif preset_id == "harmonic":
        omega = float(req.get("paramA", 1.0))
        y0 = np.array([1.0, 0.0], dtype=np.float64)
        dim = 2
        labels = ["x(t) Position", "v(t) Velocity"]
        f = lambda _t, y: np.array([y[1], -(omega * omega) * y[0]], dtype=np.float64)  # noqa: E731
        exact_fn = lambda ts: [  # noqa: E731
            [math.cos(omega * tv) for tv in ts],
            [-omega * math.sin(omega * tv) for tv in ts],
        ]
    elif preset_id == "lotka_volterra":
        y0 = np.array([2.0, 1.0], dtype=np.float64)
        dim = 2
        labels = ["Prey u(t)", "Predator v(t)"]
        f = lambda _t, y: np.array([1.1 * y[0] - 0.4 * y[0] * y[1], 0.1 * y[0] * y[1] - 0.4 * y[1]], dtype=np.float64)  # noqa: E731
    else:  # blowup_failure
        y0 = 1.0
        dim = 1
        labels = ["y(t) — Blow-up y' = y^2"]
        f = lambda _t, y: y * y  # noqa: E731
        exact_fn = lambda ts: [  # noqa: E731
            [(1.0 / (1.0 - tv)) if tv < 0.995 else None for tv in ts]
        ]

    solvers_out = []
    for name, solver in (("euler", euler), ("rk2", rk2), ("rk4", rk4)):
        res = solver(f, (t0, t_end), y0, n_steps)
        t_list = [float(v) for v in res.t]
        y_arr = np.asarray(res.y, dtype=np.float64)
        if y_arr.ndim == 1:
            y_cols = [[_clean_float(v) for v in y_arr]]
        else:
            y_cols = [[_clean_float(v) for v in y_arr[:, j]] for j in range(y_arr.shape[1])]

        end_l2 = None
        max_l2 = None
        end_linf = None
        max_linf = None
        comp_end: list[float] | None = None
        comp_max: list[float] | None = None
        if exact_fn is not None and res.success and len(t_list) > 0:
            ex = exact_fn(t_list)
            all_valid = (
                len(ex) == dim
                and all(
                    ex[j][k] is not None and y_cols[j][k] is not None
                    for j in range(dim)
                    for k in range(len(t_list))
                )
            )
            if all_valid:
                comp_end = [float(abs(y_cols[j][-1] - ex[j][-1])) for j in range(dim)]
                comp_max = [
                    float(max(abs(y_cols[j][k] - ex[j][k]) for k in range(len(t_list))))
                    for j in range(dim)
                ]
                l2_series = [
                    math.sqrt(sum((y_cols[j][k] - ex[j][k]) ** 2 for j in range(dim)))
                    for k in range(len(t_list))
                ]
                linf_series = [
                    max(abs(y_cols[j][k] - ex[j][k]) for j in range(dim))
                    for k in range(len(t_list))
                ]
                end_l2 = float(l2_series[-1])
                max_l2 = float(max(l2_series))
                end_linf = float(linf_series[-1])
                max_linf = float(max(linf_series))

        solvers_out.append({
            "method": name,
            "success": bool(res.success),
            "termination_reason": str(res.termination_reason.value if hasattr(res.termination_reason, "value") else res.termination_reason),
            "t": t_list,
            "y": y_cols,
            "steps_taken": int(res.steps_taken),
            "steps_requested": int(n_steps),
            "function_evaluations": int(res.function_evaluations),
            "end_l2_error": _clean_float(end_l2),
            "max_l2_error": _clean_float(max_l2),
            "end_linf_error": _clean_float(end_linf),
            "max_linf_error": _clean_float(max_linf),
            "per_component_end_errors": comp_end,
            "per_component_max_errors": comp_max,
            "message": str(getattr(res, "message", "")),
        })

    exact_t = np.linspace(t0, t_end, 200).tolist() if exact_fn is not None else None
    exact_y = exact_fn(exact_t) if (exact_fn is not None and exact_t is not None) else None

    return {
        "presetId": preset_id,
        "dimension": dim,
        "stateLabels": labels,
        "t0": t0,
        "tEnd": t_end,
        "nSteps": n_steps,
        "h": (t_end - t0) / n_steps,
        "exactT": exact_t,
        "exactY": exact_y,
        "solvers": solvers_out,
    }


# ---------------------------------------------------------------------------
# Lab 06 — Numerical Stability
# ---------------------------------------------------------------------------
def run_stability_lab(req: dict[str, Any]) -> dict[str, Any]:
    lam_r = float(req.get("lambdaReal", -2.0))
    lam_i = float(req.get("lambdaImag", 0.0))
    h = float(req.get("h", 0.8))
    n_steps = int(req.get("nSteps", 20))
    if not (1 <= n_steps <= 500):
        raise ValueError("nSteps must be between 1 and 500.")

    z = complex(lam_r * h, lam_i * h)
    r1 = abs(1.0 + z)
    r2 = abs(1.0 + z + 0.5 * z * z)
    r4 = abs(1.0 + z + 0.5 * z * z + (z**3) / 6.0 + (z**4) / 24.0)

    # Sampled grid for visual stability region contours (distinct from exact boundaries)
    xr = np.linspace(-3.5, 1.0, 91)
    yi = np.linspace(-3.5, 3.5, 91)
    Z = xr[None, :] + 1j * yi[:, None]
    m1 = np.minimum(np.abs(1.0 + Z), 2.5)
    m2 = np.minimum(np.abs(1.0 + Z + 0.5 * Z**2), 2.5)
    m4 = np.minimum(np.abs(1.0 + Z + 0.5 * Z**2 + (Z**3) / 6.0 + (Z**4) / 24.0), 2.5)

    # Live NUMERION Dahlquist experiment on real part (or 2D complex-equivalent system)
    t_end = h * n_steps
    if abs(lam_i) < 1e-12:
        f_d = lambda _t, y: lam_r * y  # noqa: E731
        re_e = euler(f_d, (0.0, t_end), 1.0, n_steps)
        re_2 = rk2(f_d, (0.0, t_end), 1.0, n_steps)
        re_4 = rk4(f_d, (0.0, t_end), 1.0, n_steps)
        t_list = [float(v) for v in re_4.t]
        ex_list = [math.exp(lam_r * tv) for tv in t_list]
        y_e = [_clean_float(v) for v in re_e.y]
        y_2 = [_clean_float(v) for v in re_2.y]
        y_4 = [_clean_float(v) for v in re_4.y]
    else:
        # 2D real representation of complex Dahlquist y' = (a + ib) y
        f_d2 = lambda _t, y: np.array([lam_r * y[0] - lam_i * y[1], lam_i * y[0] + lam_r * y[1]], dtype=np.float64)  # noqa: E731
        y0_2 = np.array([1.0, 0.0], dtype=np.float64)
        re_e = euler(f_d2, (0.0, t_end), y0_2, n_steps)
        re_2 = rk2(f_d2, (0.0, t_end), y0_2, n_steps)
        re_4 = rk4(f_d2, (0.0, t_end), y0_2, n_steps)
        t_list = [float(v) for v in re_4.t]
        ex_list = [math.exp(lam_r * tv) * math.cos(lam_i * tv) for tv in t_list]
        y_e = [_clean_float(v) for v in re_e.y[:, 0]]
        y_2 = [_clean_float(v) for v in re_2.y[:, 0]]
        y_4 = [_clean_float(v) for v in re_4.y[:, 0]]

    return {
        "lambdaReal": lam_r,
        "lambdaImag": lam_i,
        "h": h,
        "zReal": float(z.real),
        "zImag": float(z.imag),
        "nSteps": n_steps,
        "amplificationFactors": {"euler": float(r1), "rk2": float(r2), "rk4": float(r4)},
        "gridReal": xr.tolist(),
        "gridImag": yi.tolist(),
        "magEuler": m1.tolist(),
        "magRk2": m2.tolist(),
        "magRk4": m4.tolist(),
        "exactRealBounds": {"euler": -2.0, "rk2": -2.0, "rk4": -2.7852935634052817},
        "dahlquist": {
            "t": t_list,
            "exact": ex_list,
            "euler": y_e,
            "rk2": y_2,
            "rk4": y_4,
            "eulerSuccess": bool(re_e.success),
            "rk2Success": bool(re_2.success),
            "rk4Success": bool(re_4.success),
        },
    }


# ---------------------------------------------------------------------------
# Applied Science Case Studies (01 RC Circuit, 02 Sensor Calibration, 03 Thermal Network)
# ---------------------------------------------------------------------------
def run_applied_rc(req: dict[str, Any]) -> dict[str, Any]:
    R = float(req.get("R", 1000.0))
    C = float(req.get("C", 0.001))
    V0 = float(req.get("V0", 5.0))
    t_end = float(req.get("tEnd", 5.0))
    v_th = float(req.get("vThreshold", 1.0))

    for name, val in (("Resistance R", R), ("Capacitance C", C), ("Initial voltage V0", V0), ("Simulation horizon tEnd", t_end), ("Threshold voltage vThreshold", v_th)):
        if not math.isfinite(val):
            raise NumerionValidationError(f"{name} must be a finite real number.")
    if R <= 0.0:
        raise NumerionValidationError("Resistance R must be strictly positive (R > 0).")
    if C <= 0.0:
        raise NumerionValidationError("Capacitance C must be strictly positive (C > 0).")
    if V0 <= 0.0:
        raise NumerionValidationError("Initial voltage V0 must be strictly positive (V0 > 0).")
    if t_end <= 0.0:
        raise NumerionValidationError("Simulation horizon tEnd must be strictly positive (tEnd > 0).")
    if v_th <= 0.0:
        raise NumerionValidationError("Threshold voltage vThreshold must be strictly positive (vThreshold > 0).")

    tau = R * C
    if not math.isfinite(tau) or tau <= 0.0:
        raise NumerionValidationError("Time constant tau = R * C must be finite and strictly positive.")

    def v_exact_fn(t: float) -> float:
        x = -t / tau
        return 0.0 if x < -745.0 else V0 * math.exp(x)

    dv_dt = lambda _t, v: -v / tau  # noqa: E731
    stab_bounds = {"euler": 2.0, "rk2": 2.0, "rk4": 2.7852935634052817}

    # Empirical refinement study (observed orders, not a proof of asymptotic convergence): only include completed, linearly stable runs (h / tau <= |z*|) with finite endpoints.
    step_counts = [10, 20, 40, 80]
    v_end_exact = v_exact_fn(t_end)
    orders: dict[str, list[float | None]] = {"euler": [], "rk2": [], "rk4": []}
    order_status: dict[str, str] = {}
    for nm, slv in (("euler", euler), ("rk2", rk2), ("rk4", rk4)):
        valid_hs: list[float] = []
        valid_errs: list[float] = []
        for ns in step_counts:
            h_val = t_end / ns
            if (h_val / tau) > stab_bounds[nm]:
                continue
            r = slv(dv_dt, (0.0, t_end), V0, ns)
            if not r.success or len(r.y) == 0:
                continue
            y_end = float(r.y[-1])
            if not math.isfinite(y_end):
                continue
            valid_hs.append(h_val)
            valid_errs.append(float(absolute_error(y_end, v_end_exact)))
        if len(valid_hs) < 2:
            orders[nm] = []
            order_status[nm] = (
                f"Not reported: fewer than 2 completed stable grids (h/tau <= {stab_bounds[nm]:.3f}) "
                f"in n={step_counts}."
            )
        else:
            raw_ord = estimate_convergence_order(valid_hs, valid_errs)
            cleaned_ord = [_clean_float(v) if v is not None else None for v in raw_ord]
            orders[nm] = cleaned_ord
            if all(v is None for v in cleaned_ord):
                order_status[nm] = "Undefined (zero endpoint error / machine-precision floor reached)."
            elif any(v is None for v in cleaned_ord):
                order_status[nm] = "Partial (some consecutive pairs reached zero endpoint error)."
            else:
                order_status[nm] = (
                    f"Empirical refinement measurement from {len(valid_hs)} completed stable grids; "
                    "not proof of asymptotic convergence."
                )

    n_plot = 80
    h_plot = t_end / n_plot
    solvers_map: dict[str, dict[str, Any]] = {}
    r_4_obj = None
    for nm, slv in (("euler", euler), ("rk2", rk2), ("rk4", rk4)):
        r_obj = slv(dv_dt, (0.0, t_end), V0, n_plot)
        if nm == "rk4":
            r_4_obj = r_obj
        ratio = h_plot / tau
        is_stable = bool(r_obj.success and ratio <= stab_bounds[nm])
        solvers_map[nm] = {
            "t": [float(v) for v in r_obj.t],
            "v": [_clean_float(v) for v in r_obj.y],
            "success": bool(r_obj.success),
            "stable": is_stable,
            "stabilityRatio": float(ratio),
            "stepsTaken": int(r_obj.steps_taken),
            "stepsRequested": int(n_plot),
            "terminationReason": str(r_obj.termination_reason.value if hasattr(r_obj.termination_reason, "value") else r_obj.termination_reason),
            "functionEvaluations": int(r_obj.function_evaluations),
        }

    t_exact = np.linspace(0.0, t_end, 161).tolist()
    v_ex = [v_exact_fn(tv) for tv in t_exact]

    t_star_ex: float | None = None
    t_star_ana: float | None = None
    t_star_int: float | None = None
    th_interp_err: float | None = None
    th_status = "ok"
    th_note = ""

    if v_th >= V0:
        th_status = "threshold_above_v0"
        th_note = f"Threshold V_th = {v_th:g} V is >= initial voltage V0 = {V0:g} V; discharge never crosses from above."
    else:
        t_star_ex = -tau * math.log(v_th / V0)
        if t_star_ex > t_end:
            th_status = "outside_simulated_interval"
            th_note = (
                f"Analytical crossing t* = {t_star_ex:.6g} s lies beyond the simulated horizon "
                f"t_end = {t_end:g} s (V(t_end) = {v_end_exact:.4g} V > V_th)."
            )
        else:
            # Analytical reference bisect on exact solution
            if (v_exact_fn(0.0) - v_th) * (v_exact_fn(t_end) - v_th) <= 0.0:
                ana_res = bisect(lambda t: v_exact_fn(t) - v_th, 0.0, t_end, atol=1e-12, rtol=1e-12)
                if ana_res.converged and ana_res.root is not None:
                    t_star_ana = float(ana_res.root)

            # Numerical trajectory threshold inversion: require completed, stable, locally monotonic RK4 trajectory
            # with an explicit sign-changing bracket [t_k, t_{k+1}].
            assert r_4_obj is not None
            rk4_ratio = h_plot / tau
            if not r_4_obj.success or rk4_ratio > stab_bounds["rk4"]:
                th_status = "trajectory_unstable_or_unresolved"
                th_note = (
                    f"RK4 trajectory at n={n_plot} is unstable or failed "
                    f"(h/tau = {rk4_ratio:.3g} > {stab_bounds['rk4']:.3f}, success={r_4_obj.success}); "
                    "threshold interpolation was withheld instead of assuming monotonicity."
                )
            else:
                y4 = np.asarray(r_4_obj.y, dtype=np.float64)
                t4 = np.asarray(r_4_obj.t, dtype=np.float64)
                bracket_k: int | None = None
                for k in range(len(y4) - 1):
                    d0 = float(y4[k] - v_th)
                    d1 = float(y4[k + 1] - v_th)
                    if d0 == 0.0 or (d0 > 0.0 and d1 <= 0.0):
                        bracket_k = k
                        break
                if bracket_k is None:
                    th_status = "trajectory_unstable_or_unresolved"
                    th_note = "No sign-changing threshold bracket was found on the completed RK4 grid."
                else:
                    lo = max(0, bracket_k - 3)
                    hi = min(len(t4), lo + 8)
                    lo = max(0, hi - 8)
                    stencil_y = y4[lo:hi]
                    is_local_monotone = bool(np.all(np.diff(stencil_y) <= 1e-12))
                    if not is_local_monotone:
                        th_status = "trajectory_unstable_or_unresolved"
                        th_note = "Local RK4 trajectory around threshold is non-monotonic; interpolation withheld."
                    else:
                        loc_int = BarycentricInterpolator(t4[lo:hi], stencil_y)
                        t_left = float(t4[bracket_k])
                        t_right = float(t4[bracket_k + 1])
                        g_left = float(loc_int(t_left)) - v_th
                        g_right = float(loc_int(t_right)) - v_th
                        if g_left * g_right <= 0.0:
                            int_res = bisect(lambda t: float(loc_int(t)) - v_th, t_left, t_right, atol=1e-12, rtol=1e-12)
                            if int_res.converged and int_res.root is not None:
                                t_star_int = float(int_res.root)
                                th_interp_err = float(absolute_error(t_star_int, t_star_ex))
                                th_status = "ok"
                                th_note = (
                                    f"Resolved via local BarycentricInterpolator on [{t_left:.4g}, {t_right:.4g}] s "
                                    f"(RK4 h/tau = {rk4_ratio:.3g})."
                                )
                            else:
                                th_status = "trajectory_unstable_or_unresolved"
                                th_note = f"Threshold bisect did not converge ({int_res.termination_reason.value})."
                        else:
                            th_status = "trajectory_unstable_or_unresolved"
                            th_note = "Interpolated local bracket did not preserve opposite signs."

    delta_e = 0.5 * C * (V0 * V0 - v_end_exact * v_end_exact)
    p_fn = lambda t: (v_exact_fn(t) ** 2) / R  # noqa: E731
    e_trap = float(trapezoidal(p_fn, 0.0, t_end, 100).value)
    e_simp = float(simpson(p_fn, 0.0, t_end, 100).value)

    return {
        "R": R, "C": C, "tau": tau, "V0": V0, "tEnd": t_end, "vThreshold": v_th,
        "tExact": t_exact, "vExact": v_ex,
        "solvers": solvers_map,
        "orders": orders,
        "orderStatus": order_status,
        "tStarExact": _clean_float(t_star_ex),
        "tStarAnalyticalBisect": _clean_float(t_star_ana),
        "tStarInterpBisect": _clean_float(t_star_int),
        "thresholdInterpError": _clean_float(th_interp_err),
        "thresholdStatus": th_status,
        "thresholdNote": th_note,
        "deltaEExact": delta_e,
        "energyTrap": e_trap,
        "energySimp": e_simp,
        "energyErrTrap": float(absolute_error(e_trap, delta_e)),
        "energyErrSimp": float(absolute_error(e_simp, delta_e)),
    }


def run_applied_sensor(req: dict[str, Any]) -> dict[str, Any]:
    n_nodes = int(req.get("nNodes", 9))
    v_obs = float(req.get("vObs", 1.15))
    dv = float(req.get("deltaV", 0.002))
    sigma = float(req.get("noiseSigma", 0.005))
    if not (3 <= n_nodes <= 21):
        raise ValueError("Calibration node count must be between 3 and 21.")

    v_fn = lambda t: 0.5 + 0.01 * t + 2.0e-5 * (t**2)  # noqa: E731
    t_eq = np.linspace(0.0, 100.0, n_nodes)
    t_ch = _chebyshev_lobatto(0.0, 100.0, n_nodes)
    interp_eq = BarycentricInterpolator(t_eq, v_fn(t_eq))
    interp_ch = BarycentricInterpolator(t_ch, v_fn(t_ch))

    t_eval = np.linspace(0.0, 100.0, 201)
    v_true = v_fn(t_eval)
    v_eq = np.asarray(interp_eq(t_eval), dtype=np.float64)
    v_ch = np.asarray(interp_ch(t_eval), dtype=np.float64)

    a_q, b_q, c_q = 2.0e-5, 0.01, 0.5 - v_obs
    t_exact = (-b_q + math.sqrt(b_q * b_q - 4.0 * a_q * c_q)) / (2.0 * a_q)
    inv_r = bisect(lambda t: float(interp_ch(t)) - v_obs, 0.0, 100.0, atol=1e-12, rtol=1e-12)
    inv_p = bisect(lambda t: float(interp_ch(t)) - (v_obs + dv), 0.0, 100.0, atol=1e-12, rtol=1e-12)
    dt_obs = float(inv_p.root - inv_r.root)
    dt_first = dv / (0.01 + 4.0e-5 * t_exact)

    rng = np.random.default_rng(42)
    n_noisy = 15
    tn_eq = np.linspace(0.0, 100.0, n_noisy)
    tn_ch = _chebyshev_lobatto(0.0, 100.0, n_noisy)
    noise = rng.normal(0.0, sigma, size=n_noisy)
    v_neq = np.asarray(BarycentricInterpolator(tn_eq, v_fn(tn_eq) + noise)(t_eval), dtype=np.float64)
    v_nch = np.asarray(BarycentricInterpolator(tn_ch, v_fn(tn_ch) + noise)(t_eval), dtype=np.float64)

    try:
        interp_ch(110.0)
        extrap = {"errorType": "NONE", "message": "Unexpected"}
    except Exception as exc:
        extrap = {"errorType": type(exc).__name__, "message": str(exc)}

    return {
        "nNodes": n_nodes, "vObs": v_obs, "deltaV": dv, "noiseSigma": sigma,
        "tEval": t_eval.tolist(), "vTrue": v_true.tolist(),
        "vEq": v_eq.tolist(), "vCh": v_ch.tolist(),
        "vNoisyEq": v_neq.tolist(), "vNoisyCh": v_nch.tolist(),
        "maxErrEq": float(np.max(np.abs(v_eq - v_true))),
        "maxErrCh": float(np.max(np.abs(v_ch - v_true))),
        "maxErrNoisyEq": float(np.max(np.abs(v_neq - v_true))),
        "maxErrNoisyCh": float(np.max(np.abs(v_nch - v_true))),
        "tExact": t_exact,
        "tInverted": float(inv_r.root),
        "invErr": float(absolute_error(inv_r.root, t_exact)),
        "dtObserved": dt_obs,
        "dtFirstOrder": dt_first,
        "extrapolationError": extrap,
    }


def run_applied_thermal(req: dict[str, Any]) -> dict[str, Any]:
    t_amb = float(req.get("tAmbient", 25.0))
    g_fin = float(req.get("gFinAmbient", 3.5))
    q_die = float(req.get("qDie", 45.0))
    q_sp = float(req.get("qSpreader", 3.0))
    caps = np.array([1.5, 6.0, 18.0, 12.0], dtype=np.float64)

    def _build_g(gf: float) -> tuple[np.ndarray, np.ndarray]:
        g01, g12, g23, g13 = 8.0, 5.0, 4.0, 0.5
        ga = np.array([0.2, 0.4, 0.8, gf], dtype=np.float64)
        gm = np.array([
            [g01 + ga[0], -g01, 0.0, 0.0],
            [-g01, g01 + g12 + g13 + ga[1], -g12, -g13],
            [0.0, -g12, g12 + g23 + ga[2], -g23],
            [0.0, -g13, -g23, g23 + g13 + ga[3]],
        ], dtype=np.float64)
        return gm, ga

    g_mat, g_amb = _build_g(g_fin)
    fac = lu_factor(g_mat)
    scens = [
        ("Idle", np.array([10.0, 1.0, 0.0, 0.0])),
        ("Nominal (User)", np.array([q_die, q_sp, 0.0, 0.0])),
        ("Peak", np.array([75.0, 5.0, 0.0, 0.0])),
    ]
    scen_out = []
    t_nom = None
    for name, qv in scens:
        rhs = qv + g_amb * t_amb
        s = lu_solve(fac, rhs, A=g_mat)
        rv = residual(g_mat, s.solution, rhs)
        bwd = float(normalized_backward_error(g_mat, s.solution, rhs))
        if name.startswith("Nominal"):
            t_nom = s.solution
        scen_out.append({
            "name": name, "q": qv.tolist(), "temps": s.solution.tolist(),
            "residualMax": float(np.max(np.abs(rv))), "normalizedBackwardError": bwd,
        })

    assert t_nom is not None
    g_deg, ga_deg = _build_g(g_fin * 0.75)
    t_deg = gaussian_solve(g_deg, scens[1][1] + ga_deg * t_amb).solution
    b_nom = scens[1][1] + g_amb * t_amb
    t_res = rk4(lambda _t, temp: (b_nom - g_mat @ temp) / caps, (0.0, 100.0), np.full(4, t_amb), 1000)

    # Subsample transient for fast plotting (every 5th point)
    idx = np.arange(0, len(t_res.t), 5)
    return {
        "tAmbient": t_amb, "gFinAmbient": g_fin, "qDie": q_die, "qSpreader": q_sp,
        "nodeNames": ["Processor Die", "Heat Spreader", "Heatsink Base", "Fin Array"],
        "steadyNominal": t_nom.tolist(),
        "steadyDegraded": t_deg.tolist(),
        "dieTempRiseDegraded": float(t_deg[0] - t_nom[0]),
        "scenarios": scen_out,
        "heatInputW": float(np.sum(scens[1][1])),
        "heatRejectedW": float(np.sum(g_amb * (t_nom - t_amb))),
        "transientT": [float(t_res.t[i]) for i in idx],
        "transientY": [[float(t_res.y[i, j]) for i in idx] for j in range(4)],
        "rk4Evals": int(t_res.function_evaluations),
        "rk4Success": bool(t_res.success),
    }


# ---------------------------------------------------------------------------
# All-19 Entry Points Browser Parity Suite
# ---------------------------------------------------------------------------
def run_all_19_entry_points(_req: dict[str, Any]) -> dict[str, Any]:
    r_bis = bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12)
    r_new = newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, atol=1e-12, rtol=1e-12)
    r_sec = secant(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12)
    q_trap = trapezoidal(math.sin, 0.0, math.pi, 200)
    q_simp = simpson(math.sin, 0.0, math.pi, 200)
    A = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
    b = np.array([5.0, 6.0, 5.0])
    fac = lu_factor(A)
    y_fwd = forward_substitute(fac.L, b[fac.pivots])
    x_bwd = backward_substitute(fac.U, y_fwd)
    ls_lu = lu_solve(fac, b, A=A)
    ls_gs = gaussian_solve(A, b)
    interp = BarycentricInterpolator(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.25, 1.0]))
    ode_e = euler(lambda _t, y: -y, (0.0, 1.0), 1.0, 100)
    ode_2 = rk2(lambda _t, y: -y, (0.0, 1.0), 1.0, 100)
    ode_4 = rk4(lambda _t, y: -y, (0.0, 1.0), 1.0, 100)
    return {
        "entryPointsVerified": 19,
        "results": {
            "bisect_root": float(r_bis.root),
            "newton_root": float(r_new.root),
            "secant_root": float(r_sec.root),
            "trapezoidal_sin": float(q_trap.value),
            "simpson_sin": float(q_simp.value),
            "lu_solution": [float(v) for v in ls_lu.solution],
            "gaussian_solution": [float(v) for v in ls_gs.solution],
            "forward_backward_solution": [float(v) for v in x_bwd],
            "barycentric_0p75": float(interp(0.75)),
            "euler_end": float(ode_e.y[-1]),
            "rk2_end": float(ode_2.y[-1]),
            "rk4_end": float(ode_4.y[-1]),
            "absolute_error": float(absolute_error(r_bis.root, math.sqrt(2.0))),
            "relative_error": float(relative_error(r_bis.root, math.sqrt(2.0))),
            "convergence_order": [float(v) for v in estimate_convergence_order([0.1, 0.05, 0.025], [1e-2, 2.5e-3, 6.25e-4])],
            "residual_max": float(np.max(np.abs(residual(A, ls_gs.solution, b)))),
            "normalized_backward_error": float(normalized_backward_error(A, ls_gs.solution, b)),
        },
    }


def dispatch(action: str, payload_json: str) -> str:
    req = json.loads(payload_json) if payload_json else {}
    handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        "roots": run_roots_lab,
        "integration": run_integration_lab,
        "linalg": run_linalg_lab,
        "interpolation": run_interpolation_lab,
        "ode": run_ode_lab,
        "stability": run_stability_lab,
        "applied_rc": run_applied_rc,
        "applied_sensor": run_applied_sensor,
        "applied_thermal": run_applied_thermal,
        "verify_19": run_all_19_entry_points,
    }
    if action not in handlers:
        raise ValueError(f"Unknown Studio action: {action}")
    return json.dumps(handlers[action](req))
`;
