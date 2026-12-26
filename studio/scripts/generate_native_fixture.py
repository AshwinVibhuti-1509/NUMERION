"""Generate independently computed native Python NUMERION reference fixtures.

Runs against the frozen `src/numerion` source on native Python to produce
`studio/tests/fixtures/native_numerion_reference.json` for cross-runtime
comparison with Pyodide browser execution (NS-D005).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numerion  # noqa: E402
from numerion import (  # noqa: E402
    BarycentricInterpolator,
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

OUT_PATH = REPO_ROOT / "studio" / "tests" / "fixtures" / "native_numerion_reference.json"


def main() -> None:
    r_bis = bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12)
    r_new = newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, atol=1e-12, rtol=1e-12)
    r_sec = secant(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12)
    q_trap = trapezoidal(math.sin, 0.0, math.pi, 200)
    q_simp = simpson(math.sin, 0.0, math.pi, 200)
    A = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]], dtype=np.float64)
    b = np.array([5.0, 6.0, 5.0], dtype=np.float64)
    fac = lu_factor(A)
    y_fwd = forward_substitute(fac.L, b[fac.pivots])
    x_bwd = backward_substitute(fac.U, y_fwd)
    ls_lu = lu_solve(fac, b, A=A)
    ls_gs = gaussian_solve(A, b)
    interp = BarycentricInterpolator(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.25, 1.0]))
    ode_e = euler(lambda _t, y: -y, (0.0, 1.0), 1.0, 100)
    ode_2 = rk2(lambda _t, y: -y, (0.0, 1.0), 1.0, 100)
    ode_4 = rk4(lambda _t, y: -y, (0.0, 1.0), 1.0, 100)

    # NS-D004 Harmonic oscillator analytical 2D vector error reference (omega=1, t_end=2*pi, n=60)
    t_end_ho = 6.283185
    n_ho = 60
    ho_f = lambda _t, y: np.array([y[1], -y[0]], dtype=np.float64)  # noqa: E731
    ho_y0 = np.array([1.0, 0.0], dtype=np.float64)
    ho_rk4 = rk4(ho_f, (0.0, t_end_ho), ho_y0, n_ho)
    ho_ex = np.column_stack([np.cos(ho_rk4.t), -np.sin(ho_rk4.t)])
    ho_diff = ho_rk4.y - ho_ex
    ho_l2 = np.sqrt(np.sum(ho_diff**2, axis=1))
    ho_linf = np.max(np.abs(ho_diff), axis=1)

    fixture = {
        "generator": "native_python",
        "native_python_version": ".".join(map(str, sys.version_info[:3])),
        "native_numpy_version": np.__version__,
        "numerion_version": numerion.__version__,
        "entryPointsVerified": 19,
        "tolerances": {
            "scalar_abs": 1e-12,
            "scalar_rel": 1e-11,
            "residual_abs": 1e-14,
            "justification": (
                "IEEE-754 binary64 arithmetic across native CPython/NumPy and Pyodide WASM/NumPy "
                "agrees to ~1e-14..1e-15 on transcendental and dense linear algebra kernels; "
                "1e-12 abs / 1e-11 rel accounts for libm platform rounding differences without masking algorithmic defects."
            ),
        },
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
            "convergence_order": [
                float(v)
                for v in estimate_convergence_order([0.1, 0.05, 0.025], [1e-2, 2.5e-3, 6.25e-4])
            ],
            "residual_max": float(np.max(np.abs(residual(A, ls_gs.solution, b)))),
            "normalized_backward_error": float(normalized_backward_error(A, ls_gs.solution, b)),
        },
        "harmonic_rk4_vector_reference": {
            "t_end": t_end_ho,
            "n_steps": n_ho,
            "end_l2_error": float(ho_l2[-1]),
            "max_l2_error": float(np.max(ho_l2)),
            "end_linf_error": float(ho_linf[-1]),
            "max_linf_error": float(np.max(ho_linf)),
            "per_component_end_errors": [float(abs(ho_diff[-1, 0])), float(abs(ho_diff[-1, 1]))],
            "per_component_max_errors": [
                float(np.max(np.abs(ho_diff[:, 0]))),
                float(np.max(np.abs(ho_diff[:, 1]))),
            ],
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote native reference fixture to {OUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
