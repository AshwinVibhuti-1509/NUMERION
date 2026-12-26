# NUMERION M03 Source Walkthrough (`src/numerion/ode.py`)

This walkthrough maps every mathematical and engineering contract of M03 directly to its implementation in `src/numerion/ode.py`.

## 1. Public Data Model (`ODETerminationReason`, `ODEResult`)

- `ODETerminationReason` is an `Enum` with four exact lowercase values: `"completed"`, `"zero_length_interval"`, `"non_finite_derivative"`, and `"non_finite_state"`.
- `ODEResult` is a `@dataclass(frozen=True, slots=True)` storing read-only `float64` arrays `t` and `y`, boolean `success`, integer counters `steps_taken` and `function_evaluations`, nominal float `step_size`, and `termination_reason`.

## 2. Pre-Callback Validation Pipeline (`_validate_and_prepare`)

Before `f` is ever invoked:
1. `callable(f)` is checked (`TypeError` otherwise).
2. `t_span` is validated as a 2-element finite real sequence or 1D array (`TypeError` for bool/complex/str/timedelta; `NumerionValidationError` for wrong length/NaN/Inf; `NumerionNumericalError` for float64 overflow).
3. `y0` is classified as scalar (`is_scalar=True, dim=1`, accepting Python real scalars or 0-D real arrays) or 1D vector (`is_scalar=False, dim=len(y0)`, preserving length-1 vectors as `(m, 1)`).
4. `n_steps`, `max_steps`, and `max_trajectory_elements` are validated as positive integers (`bool` rejected).
5. Resource guards enforce `n_steps <= max_steps` and `(n_steps + 1) * (dim + 1) <= max_trajectory_elements` using arbitrary-precision Python integers (zero integer overflow risk).
6. **Binding D-05**: If `t0 == t1`, return immediately with `ZERO_LENGTH_INTERVAL`, `steps_taken=0`, `function_evaluations=0`, `step_size=0.0`, and owned read-only 1-point arrays — without ever calling `f`.

## 3. Overflow-Safe Symmetric Time-Grid Builder (`_build_time_grid`)

- Computes `h_nom = t1 / n_steps - t0 / n_steps` (avoiding `t1 - t0` overflow on wide symmetric spans like `(-1e308, 1e308)`).
- Builds `t_grid[i] = (1 - alpha) * t0 + alpha * t1` with exact endpoints `t_grid[0] = t0`, `t_grid[-1] = t1`.
- Verifies strict monotonicity (`dt[i] * sign(h_nom) > 0`) and checks every `dt[i]` against `h_nom` with the $0.1\%$ relative distortion ceiling (`_GRID_DISTORTION_RTOL = 1e-3`).
- For `rk2` and `rk4`, also constructs `t_mid[i]` strictly inside `(t_grid[i], t_grid[i+1])` and verifies midpoint symmetry within $0.1\%$.

## 4. Callback Isolation & Unmodified Exception Propagation (`_eval_scalar`, `_eval_vector`)

- Scalar IVPs pass native Python `float` `(t, y)`; vector IVPs pass `(float(t), snap)` where `snap` is a fresh `float64` copy with `snap.flags.writeable = False`.
- User callback exceptions propagate **verbatim** (same exception instance, never wrapped).
- Returned derivatives are strictly type/shape-checked and copied into a fresh `float64` array so reused mutable buffers cannot corrupt earlier stages (`k1, k2, k3, k4`).
- Non-finite derivatives (`NaN`/`Inf`) return `(val, False)` so the solver halts cleanly with `NON_FINITE_DERIVATIVE` instead of raising.

## 5. Fast-Path & Exponent-Balanced Updates (`_linear_update_*`, `_rk4_update_*`)

- Ordinary finite values take a fast direct float64 path with zero overhead.
- When operands approach extreme scales or intermediate products overflow/underflow (`<= _DBL_MIN`), the solver delegates to `_balanced_linear_update_scalar` / `_balanced_rk4_update_scalar`, performing `math.frexp` / `math.fsum` / `math.ldexp` exponent-space arithmetic.
- Consumed intermediate states that underflow or round inexactly at/below `sys.float_info.min` raise `NumerionNumericalError` (checked via exact binary integer arithmetic `_is_exact_linear_update` / `_is_exact_linear_update_exp`), preventing silent corruption while permitting exact binary representations and exact zero cancellations.

## 6. Owned Valid-Prefix Termination (`_make_prefix_result`)

Whenever a derivative or intermediate/final stage state is non-finite, `_make_prefix_result` slices `[:steps_taken + 1]`, calls `.copy()` so the returned prefix owns only its minimal memory footprint (`base is None`), marks both arrays read-only, and returns `ODEResult(success=False, ...)`.
