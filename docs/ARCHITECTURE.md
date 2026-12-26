# NUMERION Architecture (M02 — `0.2.0-dev`)

## Package Layout (`src/numerion/`)
Flat modular Python package architecture (Decision D-09):
- `__init__.py` — Public API facade and `__version__ = "0.2.0.dev0"`.
- `exceptions.py` — Exception hierarchy (`NumerionError`, `NumerionValidationError`, `NumerionNumericalError`, `NonFiniteEvaluationError`, `SingularMatrixError`).
- `_validation.py` — Frozen M01 scalar validation (stdlib-only, byte-identical to M01-FINAL).
- `roots.py` — Frozen M01 root finders (stdlib-only, byte-identical to M01-FINAL).
- `integration.py` — Frozen M01 composite quadrature (stdlib-only, byte-identical to M01-FINAL).
- `_array_validation.py` — M02 pre-coercion array validator (NumPy only).
- `analysis.py` — M01 scalar error/convergence helpers + M02 `residual` and overflow-safe `normalized_backward_error`.
- `linalg.py` — M02 explicit partial-pivoting LU (`PA = LU`), triangular substitution, `lu_solve`, `gaussian_solve`.
- `interpolation.py` — M02 `BarycentricInterpolator` (second-form barycentric Lagrange).
- `py.typed` — PEP 561 typing marker.

## Dependency & Delegation Policy (D-01)
- M01 scalar modules (`roots.py`, `integration.py`, `_validation.py`, `exceptions.py`) import only Python stdlib and `numerion`.
- M02 array modules import only Python stdlib, `numerion`, and `numpy`.
- Zero prohibited solver delegation (`numpy.linalg`, `scipy.linalg`, `scipy.interpolate`, `np.polyfit`, `np.polyval`, `np.polynomial`, `np.vander`) anywhere in `src/numerion/`. Enforced statically via `tests/unit/test_core_isolation.py`.

## M03 Explicit Fixed-Step ODE Extension (`numerion.ode`)
- Flat package layout (`src/numerion/ode.py`) exporting 5 new public symbols via `numerion.__init__` (19 total top-level APIs across 11 package files).
- Complete M01/M02 computational freeze: all 9 existing non-`__init__` package files remain byte-identical to `NUMERION-M02-R3`.
- Zero external ODE solver delegation (enforced by AST audit in `tests/unit/test_core_isolation.py`).
