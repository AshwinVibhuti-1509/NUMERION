## `v0.5.0-preview.2` — Formula Rendering Fix (2026-12-27)

A development preview, not a 1.0 release. The numerical package files, bundled wheel and retained M05-R2 limitations are unchanged.

### Fixed
- **Applied Science formulas:** the RC circuit, sensor calibration and thermal network formulas showed raw LaTeX command names because of doubled backslashes. They now render correctly, and a new Playwright test checks the displayed formulas on the Home, Laboratories, Applied Science and Academy pages. Computed results were not affected.

## `v0.5.0-preview.1` — Public Development Preview (2026-12-27)

A development preview, not a 1.0 release. All eleven `src/numerion/` package files and the bundled wheel are unchanged, and every M05-R2 release-verification limitation in `KNOWN_LIMITATIONS.md` is retained.

### Fixed
- **Studio worker initialization:** a synchronous `postMessage` failure during initialization no longer leaves the rejected promise cached, so the next run starts a fresh worker. Covered by two regression tests in `studio/tests/unit/workerManager.test.ts`.

### Changed
- **RC circuit case study:** observed orders are now labelled as empirical refinement measurements, not proof of asymptotic convergence.
- Removed machine-specific paths from published evidence files and added `.gitattributes` so files check out byte-identical on every platform.

## `0.3.0-dev` (Distribution `0.3.0.dev0`) — NUMERION-M03

### Added
- **`numerion.ode`**: Explicit fixed-step ODE solvers `euler` (Forward Euler, order 1), `rk2` (Explicit Midpoint, order 2), and `rk4` (Classical 4-stage, order 4) supporting real scalar/0-D and 1D real vector IVPs, forward and backward time spans, and zero-length intervals (binding D-05).
- **Result & Termination Contracts**: `ODETerminationReason` (`completed`, `zero_length_interval`, `non_finite_derivative`, `non_finite_state`) and frozen `ODEResult` with owned read-only `float64` arrays (`t`, `y`), exact step/evaluation counters, nominal `step_size`, and owned minimal-prefix failure snapshots.
- **Numerical & Engineering Safeguards**: Overflow-safe affine time-grid construction with 0.1% step and interior-midpoint distortion guards, arbitrary-precision `(n_steps + 1) * (dim + 1)` resource guards, isolated read-only callback state snapshots and copied derivative returns, verbatim callback exception propagation, and exponent-balanced extreme-scale updates (`math.frexp`/`math.fsum`/`math.ldexp`) with `<= sys.float_info.min` boundary representability checks.
- **Verification, Experiments, Benchmarks & Learning**: M03 unit, regression, differential, and 5 new Hypothesis property tests (12 total across M01–M03); AST no-delegation audit covering `scipy.integrate`, `mpmath.odefun`, `numpy.linalg`, and `numpy.polynomial`; examples (`examples/ode_*.py`); experiments `E-M03-01`..`E-M03-09` + Matplotlib stability-region & convergence figures; runtime/memory benchmarks (`benchmarks/m03/`); 8-file learning module (`learning/m03/`); and 26-stage Windows 11 verification harness (`verification/verify_m03_windows.ps1`).

### Preserved (Frozen)
- All 9 M01/M02 computational package modules (`roots.py`, `integration.py`, `_validation.py`, `_array_validation.py`, `analysis.py`, `exceptions.py`, `linalg.py`, `interpolation.py`, `py.typed`) preserved byte-identical to `NUMERION-M02-R3`.

## `0.2.0-dev` (Distribution `0.2.0.dev0`) — Corrective Checkpoint `M02-R3`

### Localized Numerical Boundary Guard Patch (`NU-D037`, `NU-D038`)
- **`NU-D037` (`src/numerion/linalg.py`)**: Extended Schur-complement (`_check_schur_product_underflow`) and triangular-intermediate (`_solve_triangular_entry_balanced`, plus fast-path triggers in `forward_substitute` and `backward_substitute`) boundary masks from `< sys.float_info.min` to `<= sys.float_info.min` so mathematically subnormal products and quotients that round upward onto the smallest normal number `DBL_MIN` are verified for exact binary64 representability, preserving exact `DBL_MIN` values while rejecting inexact boundary rounding with `NumerionNumericalError` (never misclassified as `SingularMatrixError`).
- **`NU-D038` (`src/numerion/linalg.py`)**: Extended forward and backward fast-path intermediate validation to trigger exponent-balanced verification whenever a nonzero numerator produces a zero quotient (`(abs_v == 0.0) & (rhs != 0.0)`), rejecting silent fast-path intermediate underflow with `NumerionNumericalError` while preserving legitimate mathematical zeros and unconsumed final-result rounding.
- **Documentation & Packaging Metadata**: Updated `README.md` (replacing stale `M02-R1` checkpoint label with `M02-R3` so rebuilt wheel/sdist metadata reflects `M02-R3`), `docs/NUMERICAL_CONTRACTS.md`, `docs/LIMITATIONS.md`, and `src/numerion/linalg.py` error/docstring wording to cover the normal/subnormal rounding boundary.

## `0.2.0-dev` (Distribution `0.2.0.dev0`) — Corrective Checkpoint `M02-R2`

### Fixed
- **`NU-D034` (`src/numerion/linalg.py`)**: Extended `_check_schur_product_underflow` with an exact binary64 significand/exponent predicate (`_is_exact_subnormal_product`) so nonzero subnormal Schur-complement products are verified independently of operand normality; exact representable subnormal products remain supported while consequential zero-flushed or inexact subnormal products raise `NumerionNumericalError` (never misclassified as `SingularMatrixError`).
- **`NU-D035` (`src/numerion/linalg.py`)**: Guarded stored binary64 triangular-substitution intermediates across recurrences (`forward_substitute`, `backward_substitute`) and across the forward-to-backward stage boundary (`lu_solve`, `gaussian_solve`) via `_is_exact_subnormal_quotient`; nonzero intermediates that underflow to `0.0` or round inexactly into binary64 subnormal storage before feeding a downstream recurrence or backward substitution raise `NumerionNumericalError`, while exact representable subnormals and original `NU-D027` cases are preserved.
- **`NU-D036` (docs, docstrings & lessons)**: Qualified numerical guarantees across `docs/NUMERICAL_CONTRACTS.md`, `docs/LIMITATIONS.md`, `docs/API_REFERENCE.md`, `learning/m02/LESSONS_01_TO_08.md`, and `src/numerion/linalg.py` docstrings (removing obsolete LU underflow wording, distinguishing exact binary64 operand comparison from computed matrix infinity norm, documenting ordinary 1–2 ULP scalar/batch interpolation tolerances vs. exact node hits, clarifying defensive `writeable = False` views, and adding an `M02-R2` educational case study).

## [0.2.0-dev (M02-R1)] — 2026-12-23

### Fixed
- **NU-D026**: `lu_factor` now rejects nonzero subdiagonal elimination multipliers that underflow to `0.0` or subnormal binary64 range (`|m| < sys.float_info.min`) and checks consequential Schur-complement product underflow, preventing silent corruption of reusable `L` factors.
- **NU-D027**: `forward_substitute` and `backward_substitute` now switch per-row to binary exponent-balanced accumulation (`math.frexp`/`math.fsum`/`math.ldexp`) on extreme scales, recovering representable solutions on subnormal-diagonal systems without altering `O(n^2 k)` complexity.
- **NU-D028**: `BarycentricInterpolator` now preserves weight dynamic range during evaluation, eliminates global node rescaling in log-sign weight construction, and uses separately scaled exponent-balanced numerator/denominator accumulation on extreme-scale rows.
- **NU-D029**: `BarycentricInterpolator.__call__` now detects exact node hits strictly on original validated binary64 coordinates (`x == nodes`) and qualifies fast-path rows individually, guaranteeing bit-for-bit scalar/batch/permutation consistency.
- **NU-D030**: `_le_scaled_product` now evaluates `|pivot| <= singular_tol * ||A||_inf` using exact 53-bit integer binary64 significands and exponents (`106`-bit product).
- **NU-D031**: `_array_validation` now whitelists real numeric NumPy dtype kinds (`'i'`, `'u'`, `'f'`), rejecting `timedelta64`/`datetime64`/structured dtypes; all M02 numerical paths execute under scoped `np.errstate(all='ignore')` with explicit checks, preserving caller `np.seterr(all='raise')`.
- **NU-D032**: Updated `experiments/m02/exp_m02_verification.py` with exact rational stored-system Hilbert references, instrumented full-stage Wilkinson growth factors, and accurate Higham (2004) stability wording in docs and lessons.
- **NU-D033**: Repaired `verification/verify_m02_windows.ps1` with a 25-stage explicit inventory, isolated 16-API wheel/sdist runtime smoke tests, metadata/isolation/AST zero-delegation checks, historical M01+M02 runs, explicit 7-ID Hypothesis JUnit XML auditing, and both failure-path self-tests (`-SelfTestFailClosed`, `-SelfTestMissingExe`).

# Changelog

## [0.3.0-dev — M03-R2] — Localized Cancellation Guard, Endpoint Comparison & Final Verification (2026-12-24)

### Fixed
- **NU-D044 (HIGH)**: In `_balanced_rk4_update_scalar`, raised `NumerionNumericalError` when severe cancellation (`abs(s_val) <= 2^-40`) exceeds the bounded exponent-alignment window of `_exact_rk4_boundary_resolve` (returns `None`), preventing false `0.0` acceptance on both consumed intermediates and final unconsumed states (e.g., `a = 2**300, slopes = [2a, 1, 1, 4a], y0 = -a`).
- **NU-D045 (MEDIUM-HIGH)**: Replaced coerced mixed-type inequality in `_raw_endpoints_distinct` with an exact integer-ratio predicate (`_exact_real_ratio`, `n0*d1 != n1*d0`) without prior `float` conversion, rejecting mixed-type distinct endpoints that collapse in binary64 (e.g., `(np.float64(2**53), 2**53 + 1)`, `(float(2**53), np.int64(2**53 + 1))`) and explicitly rejecting opaque real types whose exact coordinate ratio cannot be established, while preserving genuine zero-length intervals.
- **NU-D046 (MEDIUM)**: Corrected the installed-runtime smoke oracle in `verification/verify_m03_windows.ps1` so `euler(lambda t, y: y*y, (0.0, 1.5), 1.0, 150)` asserts `NON_FINITE_DERIVATIVE` (`steps_taken == 113`, `function_evaluations == 114`, owned read-only arrays), added a separate deliberate `NON_FINITE_STATE` smoke test (`euler(lambda t, y: 1e308, (0.0, 2.0), 1e308, 1)`), and added live `NU-D044`/`NU-D045` smoke assertions.
- **NU-D043**: Extended the reproducible fault-sensitivity campaign to 25 targeted mutants (`M01..M25`, adding `NU-D044` and `NU-D045`) and executed the hardened 29-stage Windows 11 verification harness.

### Preserved
- Retained development version `0.3.0-dev` and PEP 440 distribution version `0.3.0.dev0`.
- All 9 frozen M01/M02 package files remain byte-identical; only `src/numerion/ode.py` changed among production modules.

## [0.3.0-dev — M03-R1] — Corrective Checkpoint (2026-12-24)

### Fixed
- **NU-D039 (HIGH)**: Eliminated false exact-zero cancellation in `_balanced_linear_update_scalar`, `_balanced_rk4_update_scalar`, `_linear_update_scalar`, and `_linear_update_vector` via exact integer-mantissa exponent-space cancellation resolution; recovers representable subnormals (`-math.ulp(0.0)`) and rejects inexact subnormal/zero intermediates with `NumerionNumericalError`.
- **NU-D040 (HIGH)**: Switched RK4 weighted slope accumulation to `math.fsum` (and exponent-shifted `math.fsum` on overflow) and validated RK4 cancellation boundaries directly against the original slopes `(k1, k2, k3, k4)` without re-invoking callbacks.
- **NU-D041 (MEDIUM-HIGH)**: Added conversion-integrity guards rejecting finite nonzero wider-type inputs (`np.longdouble`, `Fraction`) that underflow to `0.0` or round inexactly at/below `DBL_MIN`, and rejecting distinct `t_span` endpoints that collapse to the same `float64` coordinate (e.g., `(2**53, 2**53 + 1)`) before calling `f`.
- **NU-D042**: Expanded M03 experiments (`E-M03-01`..`E-M03-12`), extended benchmark & memory suite, added 18 independent build-from-scratch exercises and standalone solutions (`learning/m03/INDEPENDENT_EXERCISES.md`, `INDEPENDENT_SOLUTIONS.md`), added Lesson 11 (NU-D039..NU-D041 case studies), and corrected Exercise 18 (`1e300 -> 1e308`).
- **NU-D043**: Hardened `verification/verify_m03_windows.ps1` (explicit executable check, cleared `$LASTEXITCODE`, expanded installed ODE smoke tests, Matplotlib plot stage), executed live on Windows 11, and executed reproducible 23-mutant bounded fault-sensitivity campaign.

### Preserved
- Retained development version `0.3.0-dev` and PEP 440 distribution version `0.3.0.dev0`.
- All 9 frozen M01/M02 package files remain byte-identical.

All notable changes to NUMERION are documented in this file.

## [0.2.0-dev] (PEP 440 `0.2.0.dev0`) — NUMERION-M02
### Added
- `numerion._array_validation`: Pre-coercion array validation rejecting booleans, complex values, numeric strings, object-dtype arrays, ragged sequences, non-finite values, float64 conversion overflow, and invalid shapes without aliasing caller memory.
- `numerion.exceptions.SingularMatrixError(NumerionNumericalError)`: Dedicated exception for exact or tolerance-triggered matrix singularity.
- `numerion.linalg`: Explicit partial-pivoting LU factorization (`lu_factor`, `PA = LU`), `forward_substitute`, `backward_substitute`, `lu_solve`, `gaussian_solve`, and immutable dataclasses `LUFactorization` and `LinearSolveResult` (supporting 1D `(n,)` and 2D `(n, k)` RHS, late `L` row swaps, scale-aware `near_singular`, extreme-scale multiplier underflow guard, and $O(n^2)$ tampered-factorization validation).
- `numerion.analysis`: `residual(A, x, b)` and overflow-safe `normalized_backward_error(A, x, b)` using exact binary exponent scaling (`math.frexp`/`math.ldexp`).
- `numerion.interpolation`: `BarycentricInterpolator` (second-form barycentric Lagrange, capacity scaling + midpoint-shifted log-sign fallback, exact node hits, $d_{\min}$-scaled near-node evaluation, chunked batch evaluation, opt-in extrapolation `allow_extrapolation=False`, `max_nodes=1000`).
- Comprehensive M02 test suite (unit, adversarial regression, differential against NumPy/SciPy/mpmath/Fraction, Hypothesis properties, and updated AST dependency-isolation & no-delegation audit).
- M02 examples, verification experiments (`E-M02-01`..`E-M02-07`), benchmarks, learning curriculum (`learning/m02/`, Lessons 01–08 + 14 exercises + separated hints/solutions + interview questions), and Windows verification harness (`verify_m02_windows.ps1`).

### Preserved
- M01 scalar modules (`roots.py`, `integration.py`, `_validation.py`, `py.typed`) preserved byte-identical to `NUMERION-M01-FINAL`.
- All M01 scalar functions in `analysis.py` and M01 exception classes in `exceptions.py` preserved AST-identical.

## [0.1.0-dev] (PEP 440 `0.1.0.dev0`) — NUMERION-M01-FINAL
- Accepted scalar computational core (`roots`, `integration`, `analysis`, `exceptions`, `_validation`) with zero mandatory third-party dependencies, 24/24 Windows 11 PowerShell 5.1 / Python 3.13.17 verification pass (71/71 pytest, 3/3 Hypothesis non-skipped, Ruff check + format PASS).

## [0.0.0-m00-r2] — NUMERION-M00-R2
- Accepted architecture freeze baseline and mathematical contract specification (Decisions D-01 through D-09).

## [0.5.0-dev] — NUMERION-M05 (2026-12-24)

### Added & Hardened
- **NU-D052 (Graphical Payload Validation):** Full Pillow raster decoding for PNG outputs (rejects signature-only corrupt PNGs, truncated payloads, invalid base64, masquerading JPEGs, empty payloads, and excessive dimensions) and structural XML validation for SVG outputs (rejecting DTD/ENTITY and external URLs, explicitly labeled `structural_xml_only`). Declared `pillow>=10.0` in both `edu` and `verify` extras.
- **NU-D053 (Same-Kernel Provenance):** Injects `PROVENANCE_CELL_ID = "numerion-m05-kernel-provenance"` into a disposable execution copy of every executed notebook kernel (canonical sources unchanged), validating `run_id`, `notebook_id`, `sys.executable`, `sys.prefix`, Python version, `numerion.__version__`, `numerion.__file__`, allowed package roots, dependency versions, and 1-to-1 authored cell correspondence.
- **NU-D054 (Portable Verification Orchestrator & Windows Harness):** Added `tools/verify_release.py` (`quick`/`standard`/`full` profiles, 15 fail-closed self-tests) and restored standalone Windows harness `verification/verify_m05_windows.ps1` + `verification/README_WINDOWS_VERIFICATION_M05.md`.
- **NU-D055 (Acceptance Matrix Restoration):** Restored original Command 15 `G01`–`G24` cross-reference without reassigning IDs alongside the separate M05 acceptance matrix `M05-G01`–`M05-G34`.
- **Reproducible Benchmarks & Mutation Campaign:** Added `benchmarks/m05/run_benchmarks.py` (89 cases, 531 raw trials) and `tools/run_mutation_campaign.py` (6/9 valid mutants killed, 66.67%).
- **Tests:** Added 23 M05 verifier hardening tests (`tests/m05/test_m05_verifier_hardening.py`). Full suite: 267 passed, 1 skipped (platform binary64 `longdouble`); Hypothesis: 17/17 passed.

### Unchanged / Preserved
- All 10 frozen M03-R2 computational files remain byte-identical.
- Sole mandatory runtime dependency remains `numpy>=2.1,<3.0`.
