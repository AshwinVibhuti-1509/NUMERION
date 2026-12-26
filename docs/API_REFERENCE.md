# NUMERION Public API Reference (`0.4.0.dev0`)

This reference is audited directly against live production source via `tools/audit_api_documentation.py`. All 34 public symbols in `numerion.__all__` (19 numerical entry points, 7 result dataclasses, 2 enums, 5 exceptions, and `__version__`) are documented below.

Navigation: [README](../README.md) | [Getting Started](GETTING_STARTED.md) | [Installation](INSTALLATION.md) | [Scientific Studio](SCIENTIFIC_STUDIO.md) | [Numerical Contracts](NUMERICAL_CONTRACTS.md) | [Limitations](LIMITATIONS.md)

## 1. Exception Hierarchy

- `NumerionError(Exception)`: Base exception for all library errors.
- `NumerionValidationError(NumerionError, ValueError)`: Invalid arguments, domain violations (e.g., disabled extrapolation), or malformed shapes.
- `NumerionNumericalError(NumerionError)`: Severe floating-point breakdown, underflow/cancellation guards, or numerical failure.
- `NonFiniteEvaluationError(NumerionNumericalError)`: Non-finite (`NaN`/`inf`) callback return or intermediate state where exceptions are contracted.
- `SingularMatrixError(NumerionNumericalError)`: Zero or near-singular pivot encountered during LU factorization or triangular substitution.

## 2. Root Finding (`numerion.roots`)

### Enum: `TerminationReason`
Members and values:
- `COMPUTED_ZERO = "computed_zero"` (floating-point zero encountered; not a proof of an exact mathematical root)
- `TOLERANCE_MET = "tolerance_met"`
- `RESIDUAL_TOLERANCE_MET = "residual_tolerance_met"`
- `MAX_ITERATIONS_REACHED = "max_iterations_reached"`
- `ZERO_DERIVATIVE = "zero_derivative"`
- `DENOMINATOR_ZERO = "denominator_zero"`
- `DENOMINATOR_CANCELLATION = "denominator_cancellation"`
- `NON_FINITE_EVALUATION = "non_finite_evaluation"`
- `NON_FINITE_ARITHMETIC = "non_finite_arithmetic"`
- `FLOATING_POINT_STAGNATION = "floating_point_stagnation"`

### Dataclasses: `RootTraceEntry`, `RootResult`, `BisectionResult`
- `RootTraceEntry`: `iteration: int`, `x: float`, `fx: float`, `step_or_enclosure: float | None`.
- `RootResult`: `root: float | None`, `converged: bool`, `iterations: int`, `function_evaluations: int`, `derivative_evaluations: int`, `residual: float | None`, `termination_reason: TerminationReason`, `trace: tuple[RootTraceEntry, ...] | None = None`.
- `BisectionResult(RootResult)`: adds `bracket: tuple[float, float] | None = None`, `bracket_half_width: float | None = None`, `candidate_enclosure: float | None = None`.

### `bisect`
```python
# signature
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
) -> BisectionResult
```
Bracketed bisection requiring opposite signs at finite `a`, `b` (or an endpoint computed zero). Returns `BisectionResult` with `candidate_enclosure` distinguishing candidate error bound from `bracket_half_width`.

### `newton`
```python
# signature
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
) -> RootResult
```
Newton-Raphson iteration. Returns `converged=False` with `ZERO_DERIVATIVE`, `NON_FINITE_EVALUATION`, `NON_FINITE_ARITHMETIC`, or `MAX_ITERATIONS_REACHED` on failure. Reports both `function_evaluations` and `derivative_evaluations`.

### `secant`
```python
# signature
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
) -> RootResult
```
Derivative-free secant method with exponent-balanced step arithmetic and denominator cancellation detection (`DENOMINATOR_ZERO` / `DENOMINATOR_CANCELLATION`).

```python
import math
from numerion import bisect, newton, secant

f = lambda x: math.cos(x) - x
df = lambda x: -math.sin(x) - 1.0
rb = bisect(f, 0.0, 1.0, atol=1e-12, rtol=1e-12)
rn = newton(f, df, 0.5, atol=1e-12, rtol=1e-12)
rs = secant(f, 0.0, 1.0, atol=1e-12, rtol=1e-12)
assert rb.converged and rn.converged and rs.converged
```

## 3. Composite Numerical Integration (`numerion.integration`)

### Dataclass: `QuadratureResult`
Fields: `value: float`, `subintervals: int`, `step_size: float`, `function_evaluations: int`, `bounds: tuple[float, float]`.

### `trapezoidal` and `simpson`
```python
# signature
def trapezoidal(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int,
    *,
    max_subintervals: int = 10_000_000,
) -> QuadratureResult

def simpson(
    f: Callable[[float], float],
    a: float,
    b: float,
    n: int,
    *,
    max_subintervals: int = 10_000_000,
) -> QuadratureResult
```
`trapezoidal` accepts any `n >= 1`; `simpson` requires even `n >= 2`. Both support signed bounds (`b < a`), equal bounds (`a == b`), enforce `max_subintervals`, and raise `NumerionNumericalError` on distorted grids or intermediate underflow.

```python
import math
from numerion import simpson, trapezoidal

qt = trapezoidal(math.sin, 0.0, math.pi, 100)
qs = simpson(math.sin, 0.0, math.pi, 100)
assert abs(qt.value - 2.0) < 1e-3 and abs(qs.value - 2.0) < 1e-7
```

## 4. Dense Pivoted Linear Algebra (`numerion.linalg`)

### Dataclasses: `LUFactorization`, `LinearSolveResult`
- `LUFactorization`: `pivots: np.ndarray` (1-D int64 permutation where `A[pivots, :] ≈ L @ U` (floating-point approximate reconstruction)), `L: np.ndarray` (unit lower triangular, read-only), `U: np.ndarray` (upper triangular, read-only), `swap_count: int`, `matrix_inf_norm: float`, `min_abs_pivot: float`, `near_singular: bool`.
- `LinearSolveResult`: `solution: np.ndarray`, `residual: np.ndarray | None`, `residual_inf_norm: float | np.ndarray | None`, `normalized_backward_error: float | np.ndarray | None`, `swap_count: int`.

### Functions
```python
# signature
def lu_factor(A: Any, *, singular_tol: float = 0.0) -> LUFactorization
def forward_substitute(L: Any, b: Any, *, unit_diagonal: bool = False) -> np.ndarray
def backward_substitute(U: Any, b: Any) -> np.ndarray
def lu_solve(factorization: LUFactorization, b: Any, *, A: Any | None = None) -> LinearSolveResult
def gaussian_solve(A: Any, b: Any, *, singular_tol: float = 0.0) -> LinearSolveResult
```
Raises `SingularMatrixError` on zero or below-threshold pivots (`singular_tol` is a numerical criterion, not exact mathematical rank).

```python
import numpy as np
from numerion import backward_substitute, forward_substitute, gaussian_solve, lu_factor, lu_solve

A = np.array([[2.0, 1.0], [4.0, 3.0]], dtype=np.float64)
b = np.array([3.0, 7.0], dtype=np.float64)
fac = lu_factor(A)
res1 = lu_solve(fac, b, A=A)
res2 = gaussian_solve(A, b)
y = forward_substitute(fac.L, b[fac.pivots], unit_diagonal=True)
x = backward_substitute(fac.U, y)
assert float(np.max(np.abs(res1.solution - res2.solution))) < 1e-14
assert float(np.max(np.abs(x - res1.solution))) < 1e-14
```

## 5. Polynomial Interpolation (`numerion.interpolation`)

### Class: `BarycentricInterpolator`
```python
# signature
class BarycentricInterpolator:
    def __init__(
        self,
        nodes: Any,
        values: Any,
        *,
        allow_extrapolation: bool = False,
        max_nodes: int = 1000,
    ) -> None: ...
    def __call__(self, x: Any) -> float | np.ndarray: ...
```
Read-only properties: `nodes`, `values`, `weights`, `domain`. Second-form barycentric evaluation is forward stable for node sets with small Lebesgue constant (such as Chebyshev nodes) and returns exact `values[j]` on node hits. `max_nodes` is an operational resource guard, not a numerical stability guarantee.

```python
import numpy as np
from numerion import BarycentricInterpolator

p = BarycentricInterpolator([0.0, 1.0, 2.0], [1.0, 3.0, 7.0])
assert float(p(1.5)) == 4.75
assert np.allclose(p(np.array([0.0, 1.0, 2.0])), [1.0, 3.0, 7.0])
```

## 6. Explicit Fixed-Step ODE Solvers (`numerion.ode`)

### Enum: `ODETerminationReason`
Members and values:
- `COMPLETED = "completed"`
- `ZERO_LENGTH_INTERVAL = "zero_length_interval"`
- `NON_FINITE_DERIVATIVE = "non_finite_derivative"`
- `NON_FINITE_STATE = "non_finite_state"`

### Dataclass: `ODEResult`
Fields: `t: np.ndarray` (1-D read-only, owned), `y: np.ndarray` (1-D scalar or 2-D vector, read-only, owned), `success: bool`, `steps_taken: int`, `function_evaluations: int`, `step_size: float`, `termination_reason: ODETerminationReason`.

### Functions: `euler`, `rk2`, `rk4`
```python
# signature
def euler(
    f: Callable[[float, Any], Any],
    t_span: Any,
    y0: Any,
    n_steps: int,
    *,
    max_steps: int = 1_000_000,
    max_trajectory_elements: int = 10_000_000,
) -> ODEResult

def rk2(
    f: Callable[[float, Any], Any],
    t_span: Any,
    y0: Any,
    n_steps: int,
    *,
    max_steps: int = 1_000_000,
    max_trajectory_elements: int = 10_000_000,
) -> ODEResult

def rk4(
    f: Callable[[float, Any], Any],
    t_span: Any,
    y0: Any,
    n_steps: int,
    *,
    max_steps: int = 1_000_000,
    max_trajectory_elements: int = 10_000_000,
) -> ODEResult
```
`rk2` implements the explicit midpoint method. `max_trajectory_elements` bounds output array elements (not total process RAM). On non-finite derivative or state, solvers return `success=False` with a valid finite prefix.

```python
import math
from numerion import euler, rk2, rk4

re = euler(lambda _t, y: -y, (0.0, 1.0), 1.0, 20)
r2 = rk2(lambda _t, y: -y, (0.0, 1.0), 1.0, 20)
r4 = rk4(lambda _t, y: -y, (0.0, 1.0), 1.0, 20)
assert re.success and r2.success and r4.success
assert abs(float(r4.y[-1]) - math.exp(-1.0)) < abs(float(r2.y[-1]) - math.exp(-1.0))
```

## 7. Numerical Diagnostics (`numerion.analysis`)

```python
# signature
def absolute_error(approx: float, reference: float) -> float
def relative_error(approx: float, reference: float) -> float
def estimate_convergence_order(step_sizes: Iterable[float], errors: Iterable[float]) -> tuple[float | None, ...]
def residual(A: Any, x: Any, b: Any) -> np.ndarray
def normalized_backward_error(A: Any, x: Any, b: Any) -> float | np.ndarray
```

```python
import numpy as np
from numerion import (
    absolute_error,
    estimate_convergence_order,
    normalized_backward_error,
    relative_error,
    residual,
)

assert absolute_error(1.01, 1.0) == 0.010000000000000009
assert abs(relative_error(1.01, 1.0) - 0.01) < 1e-15
orders = estimate_convergence_order([0.5, 0.25, 0.125], [0.25, 0.0625, 0.015625])
assert all(abs(float(o) - 2.0) < 1e-12 for o in orders)
A = np.array([[2.0, 0.0], [0.0, 4.0]])
x = np.array([1.0, 2.0])
b = np.array([2.0, 8.0])
assert float(np.max(np.abs(residual(A, x, b)))) == 0.0
assert float(normalized_backward_error(A, x, b)) == 0.0
```
