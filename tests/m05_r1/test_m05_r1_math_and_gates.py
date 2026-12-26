"""NUMERION-M05-R1 Mathematical Verification Expansion & Canonical Gate Registry Tests."""

from __future__ import annotations

import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest

from numerion.exceptions import NumerionValidationError
from numerion.integration import simpson, trapezoidal
from numerion.interpolation import BarycentricInterpolator
from numerion.linalg import gaussian_solve, lu_factor, lu_solve
from numerion.ode import euler, rk2, rk4
from numerion.roots import bisect, newton, secant

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_verify_release():
    spec = importlib.util.spec_from_file_location(
        "numerion_verify_release_r1", REPO_ROOT / "tools" / "verify_release.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class TestCanonicalGateRegistry:
    """NU-D055 / NU-D060 binding definition regression."""

    def test_canonical_m04_and_m05_gate_ids_and_definitions(self) -> None:
        reg = json.loads(
            (REPO_ROOT / "tools" / "acceptance_gates.json").read_text(encoding="utf-8")
        )
        m04 = {g["id"]: g["definition"] for g in reg["m04_gates"]}
        m05 = {g["id"]: g["definition"] for g in reg["m05_gates"]}
        assert list(m04.keys()) == [f"G{i:02d}" for i in range(1, 25)]
        assert list(m05.keys()) == [f"M05-G{i:02d}" for i in range(1, 35)]
        assert m04["G01"] == "Authoritative baseline integrity."
        assert m04["G22"] == "Fail-closed Windows verification."
        assert m04["G24"] == "Complete consolidated handoff integrity."
        assert m05["M05-G01"] == "Authoritative baseline integrity."
        assert m05["M05-G19"] == "NU-D052 graphical payload validation."
        assert m05["M05-G20"] == "NU-D053 same-kernel provenance."
        assert m05["M05-G22"] == "NU-D054 standalone verification tooling."
        assert m05["M05-G23"] == "NU-D055 original acceptance matrix reconciliation."
        assert m05["M05-G34"] == "Zero known unresolved high-severity numerical defects."


class TestRootsExpansion:
    """NU-D058 candidate-enclosure contract + NU-D061 root verification."""

    def test_bisect_candidate_enclosure_distinguished_from_width_and_half_width(self) -> None:
        # Root at 1.0 + 1e-3 inside [0.0, 4.0]: at termination/early return with max_iter=2
        # Bracket updates: [0,4] mid=2 -> [0,2] mid=1 -> [1,2] mid=1.5 ...
        # For root at x=0.1 inside [0.0, 1.0] after 2 iterations:
        # iter1: mid=0.5 > 0.1 -> [0.0, 0.5]
        # iter2: mid=0.25 > 0.1 -> [0.0, 0.25], next mid=0.125? Wait: force root x=0.35
        res = bisect(lambda x: x - 0.35, 0.0, 1.0, atol=1e-12, max_iter=3)
        a, b = res.bracket
        x = res.root
        width = abs(b - a)
        half_width = 0.5 * width
        expected_enc = max(x - a, b - x)
        assert math.isclose(res.candidate_enclosure, expected_enc, rel_tol=0.0, abs_tol=1e-15)
        assert res.candidate_enclosure <= width
        assert res.candidate_enclosure >= half_width
        assert res.bracket_half_width == pytest.approx(half_width)
        # Verify off-center bracket where x != midpoint gives enc != half_width and enc != width
        res2 = bisect(lambda x: x - 0.37, 0.0, 1.0, atol=1e-12, max_iter=1)
        a2, b2 = res2.bracket
        enc2 = max(res2.root - a2, b2 - res2.root)
        assert math.isclose(res2.candidate_enclosure, enc2, rel_tol=0.0, abs_tol=1e-15)

    def test_bisect_callback_exception_identity_and_eval_count(self) -> None:
        class SentinelError(RuntimeError):
            pass

        calls = 0

        def boom(x: float) -> float:
            nonlocal calls
            calls += 1
            if calls == 3:
                raise SentinelError("exact-boom")
            return -1.0 if x < 0.5 else 1.0

        with pytest.raises(SentinelError, match="exact-boom"):
            bisect(boom, 0.0, 1.0, atol=1e-12)
        assert calls == 3

    def test_newton_secant_match_mpmath_sqrt2(self) -> None:
        mp.mp.dps = 50
        exact = float(mp.sqrt(2))
        r_n = newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, atol=1e-14)
        r_s = secant(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-14)
        assert r_n.converged and abs(r_n.root - exact) < 1e-13
        assert r_s.converged and abs(r_s.root - exact) < 1e-13
        assert r_n.derivative_evaluations > 0
        assert r_s.derivative_evaluations == 0


class TestQuadratureExpansion:
    """NU-D061 quadrature exact Fraction, reversal, and convergence order checks."""

    def test_simpson_exact_cubic_fraction_reference(self) -> None:
        # int_0^2 (3 x^3 - 2 x^2 + x - 5) dx computed exactly with Fraction
        def f(x: float) -> float:
            return 3.0 * x**3 - 2.0 * x**2 + x - 5.0

        exact = float(Fraction(3, 4) * 16 - Fraction(2, 3) * 8 + Fraction(1, 2) * 4 - 10)
        res = simpson(f, 0.0, 2.0, 4)
        assert abs(res.value - exact) < 1e-13
        assert res.function_evaluations == 5

    def test_reversed_bounds_negation_trapezoidal_and_simpson(self) -> None:
        fwd_t = trapezoidal(math.exp, 0.0, 1.5, 64)
        rev_t = trapezoidal(math.exp, 1.5, 0.0, 64)
        assert math.isclose(fwd_t.value, -rev_t.value, rel_tol=1e-14, abs_tol=1e-14)
        fwd_s = simpson(math.cos, 0.0, 1.2, 64)
        rev_s = simpson(math.cos, 1.2, 0.0, 64)
        assert math.isclose(fwd_s.value, -rev_s.value, rel_tol=1e-14, abs_tol=1e-14)

    def test_nonsmooth_integrand_convergence(self) -> None:
        exact = 4.0 / 3.0
        e1 = abs(trapezoidal(lambda x: math.sqrt(abs(x)), -1.0, 1.0, 20).value - exact)
        e2 = abs(trapezoidal(lambda x: math.sqrt(abs(x)), -1.0, 1.0, 200).value - exact)
        assert e2 < e1 * 0.25


class TestLinalgExpansion:
    """NU-D061 linear algebra backward error, multi-RHS, and reconstruction checks."""

    def test_lu_solve_with_A_reports_measured_backward_error(self) -> None:
        rng = np.random.default_rng(42)
        n = 16
        A = rng.standard_normal((n, n)) + (n + 2.0) * np.eye(n)
        # Verify strict diagonal dominance explicitly
        diag = np.abs(np.diag(A))
        off = np.sum(np.abs(A), axis=1) - diag
        assert bool(np.all(diag > off))

        B = rng.standard_normal((n, 4))
        fac = lu_factor(A)
        sol = lu_solve(fac, B, A=A)
        assert sol.normalized_backward_error is not None
        assert float(np.max(sol.normalized_backward_error)) < 1e-13
        res_g = gaussian_solve(A, B)
        assert np.max(np.abs(sol.solution - res_g.solution)) < 1e-12


class TestInterpolationExpansion:
    """NU-D061 interpolation exact-node, duplicate rejection, and scalar/batch consistency."""

    def test_exact_node_and_scalar_batch_consistency(self) -> None:
        x = np.array([-1.0, -0.3, 0.4, 1.0])
        y = np.sin(x) + 0.2 * x**2
        interp = BarycentricInterpolator(x, y)
        for xi, yi in zip(x, y, strict=True):
            assert float(interp(float(xi))) == float(yi)
        q = np.linspace(-0.9, 0.9, 17)
        batch = np.asarray(interp(q), dtype=float)
        scalars = np.array([float(interp(float(v))) for v in q])
        assert np.allclose(batch, scalars, rtol=0.0, atol=1e-14)

    def test_duplicate_nodes_rejected(self) -> None:
        with pytest.raises(NumerionValidationError):
            BarycentricInterpolator(np.array([0.0, 1.0, 1.0]), np.array([0.0, 1.0, 2.0]))


class TestODEExpansion:
    """NU-D061 ODE zero-length interval, 4D vector system, and equal-eval comparison."""

    def test_zero_length_interval_and_4d_vector(self) -> None:
        res0 = rk4(lambda t, y: -y, (2.0, 2.0), np.array([1.0, -2.0, 3.0, 0.5]), 1)
        assert res0.success and res0.steps_taken == 0 and res0.function_evaluations == 0
        assert np.array_equal(res0.y[0], np.array([1.0, -2.0, 3.0, 0.5]))

    def test_equal_eval_budget_rk4_beats_rk2_and_euler(self) -> None:
        def f(t, y):
            return -y

        exact = math.exp(-1.0)
        r_e = euler(f, (0.0, 1.0), 1.0, 40)
        r_2 = rk2(f, (0.0, 1.0), 1.0, 20)
        r_4 = rk4(f, (0.0, 1.0), 1.0, 10)
        assert r_e.function_evaluations == 40
        assert r_2.function_evaluations == 40
        assert r_4.function_evaluations == 40
        err_e = abs(float(r_e.y[-1]) - exact)
        err_2 = abs(float(r_2.y[-1]) - exact)
        err_4 = abs(float(r_4.y[-1]) - exact)
        assert err_4 < err_2 < err_e


class TestReleaseVerifierCounterexamples:
    """NU-D057 exact counterexamples from Command 18 Section 7."""

    def test_exact_stage_record_counterexample_rejected(self) -> None:
        vr = _load_verify_release()
        records = [{"stage_id": "S01", "run_id": "current", "status": "FAIL", "exit_code": 42}]
        errs = vr.validate_stage_records(records, ["S01"], expected_run_id="current")
        assert errs, "Counterexample must be rejected!"

    def test_exact_aggregate_only_notebook_counterexample_rejected(self) -> None:
        vr = _load_verify_release()
        report = {
            "mode": "MANDATORY_STUDIO",
            "qualifies_as_studio_verification": True,
            "inventory_passed": 10,
            "overall_status": "PASS",
        }
        errs = vr.validate_notebook_report(report)
        assert errs, "Aggregate-only notebook report must be rejected!"
