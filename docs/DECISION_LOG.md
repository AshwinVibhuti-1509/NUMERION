# NUMERION Architecture Decision Log (D-01 – D-09)

All nine owner-approved architecture decisions remain binding in M02:

- **D-01**: M01 scalar algorithms remain stdlib-only; `numpy>=2.1,<3.0` is the sole mandatory third-party runtime dependency from M02 onward.
- **D-02**: Iterative numerical non-convergence returns structured failed results (`RootResult` / `BisectionResult`).
- **D-03**: Direct numerical breakdown raises documented numerical exceptions (`NumerionNumericalError`, `NonFiniteEvaluationError`, `SingularMatrixError`).
- **D-04**: Polynomial extrapolation is opt-in (`allow_extrapolation=False`); default `max_nodes=1000`.
- **D-05**: Valid zero-length ODE intervals return zero-step results (deferred to M03; not implemented in M02).
- **D-06**: `lu_solve` consistently returns `LinearSolveResult` (with diagnostic fields set to `None` when `A=None`).
- **D-07**: Reversed numerical integration bounds remain supported.
- **D-08**: Python `>=3.12` and MIT License.
- **D-09**: Flat modular Python package architecture under `src/numerion/`.

- **M03-01 (Explicit Midpoint RK2)**: `rk2` implements the explicit midpoint method ($c=[0, 1/2], b=[0, 1]$), explicitly distinct from Heun's method on nonlinear IVPs.
- **M03-02 (Owned Minimal Prefix on Failure)**: On `NON_FINITE_DERIVATIVE` or `NON_FINITE_STATE`, `ODEResult.t` and `ODEResult.y` are copied to minimal owned read-only buffers rather than slicing views into the full preallocated trajectory.
- **M03-03 (0.1% Time-Grid Distortion Ceiling)**: Unresolvable floating-point time grids or collapsed midpoints raise `NumerionNumericalError` rather than integrating on silently distorted steps.
