# NUMERION Verification Guide (M02)

## Test Layers
1. **Unit Tests (`tests/unit/`)**: `test_roots.py`, `test_integration.py`, `test_analysis.py`, `test_validation_and_exceptions.py`, `test_core_isolation.py`, `test_array_validation.py`, `test_linalg.py`, `test_matrix_diagnostics.py`, `test_interpolation.py`.
2. **Adversarial & Regression Tests (`tests/regression/`)**: `test_regression_m01.py` (all M01 defect regressions preserved) and `test_regression_m02.py`.
3. **Differential Tests (`tests/differential/`)**: `test_differential.py` (M01) and `test_differential_m02.py` (comparing against `numpy.linalg.solve`, `scipy.linalg.lu`, `scipy.interpolate.BarycentricInterpolator`, `mpmath`, and `fractions.Fraction`).
4. **Property-Based Tests (`tests/properties/`)**: `test_properties.py` (5 deterministic invariant tests + 5 Hypothesis property tests covering both M01 and M02).

## Static & Packaging Verification
- AST isolation & no-delegation audit (`tests/unit/test_core_isolation.py`).
- M01 scalar preservation audit (byte-identical `roots.py`, `integration.py`, `_validation.py`, `py.typed`; AST-identical M01 scalar functions and exceptions).
- Ruff lint (`ruff check`) and format (`ruff format --check`) under Python 3.12+ rules.
- Windows 11 PowerShell 5.1 + Python 3.13.17 end-to-end verification harness (`verification/verify_m02_windows.ps1`), including isolated wheel and sdist installs, JUnit XML non-skip Hypothesis verification, and `-SelfTestFailClosed`.

## M02-R1 Verification Upgrades (NU-D032, NU-D033)

- **Exact rational Hilbert reference**: `experiments/m02/exp_m02_verification.py` solves the stored binary64 Hilbert system `H x = b` and computes `kappa_inf(H)` in exact `fractions.Fraction` arithmetic, separating RHS rounding drift from solver forward error.
- **Instrumented Wilkinson growth**: Measures both full-stage elimination growth (`max_{k,i,j} |U^(k)_{ij}| / max |A_{ij}|`) and final-U growth ratio alongside Gaussian random matrix comparisons.
- **25-stage Windows 11 harness**: `verification/verify_m02_windows.ps1` enforces an explicit 25-stage inventory, isolated (`python -I`, outside-repo) 16-API wheel & sdist runtime smoke checks, metadata/isolation/AST zero-delegation checks, historical M01+M02 runs, explicit 7-ID Hypothesis JUnit XML non-skip auditing, and two negative-path self-tests (`-SelfTestFailClosed` and `-SelfTestMissingExe`).

## M03 Verification Matrix
- Unit, stage-order, callback-isolation, and failure-prefix tests: `tests/unit/test_ode.py`
- Extreme-scale, time-grid, and adversarial regression tests: `tests/regression/test_regression_m03.py`
- Differential (`Fraction`, `mpmath`, `scipy.integrate.solve_ivp`), convergence-order, and Dahlquist stability tests: `tests/differential/test_differential_m03.py`
- Hypothesis property tests (5 new M03 properties; 12 total): `tests/properties/test_properties.py`
- Bounded fault-sensitivity campaign: 18/18 mutants killed (100%).
- Windows 11 26-stage verification harness: `verification/verify_m03_windows.ps1`.

## M03-R1 Corrective Verification (`0.3.0-dev` / `0.3.0.dev0`)

- Adds `tests/regression/test_regression_m03_r1.py` covering `NU-D039`, `NU-D040`, and `NU-D041` (scalar and vector paths).
- Expands `experiments/m03/exp_m03_verification.py` to 12 experiments (`E-M03-01`..`E-M03-12`, including `Fraction` exact recurrence stages, max-trajectory error, equal-evaluation budget, `mpmath` stability boundary, and live NU-D039..NU-D041 reproductions).
- Expands `benchmarks/m03/benchmark_m03.py` with warm-up, raw timings, min/median/max/p90, actual & theoretical bytes, peak `tracemalloc`, and qualified SciPy comparison.
- Hardens `verification/verify_m03_windows.ps1` with explicit executable resolution, cleared `$LASTEXITCODE`, expanded wheel/sdist ODE smoke tests, and Matplotlib plot generation.

## M04 Scientific Studio & Consolidated Verification
- **Automated Notebook Runner**: `tools/verify_notebooks.py` executes all 10 Scientific Studio notebooks (`00_welcome.ipynb`..`09_thermal_network.ipynb`) in fresh kernels (`nbformat` + `nbclient`, `allow_errors=False`) and verifies negative-path failure detection.
- **API & Documentation Audit**: `tools/audit_api_documentation.py` checks all 34 `__all__` exports, 19 production signatures, relative local links, and executable Markdown code blocks.
- **Scientific Figures**: `tools/generate_scientific_figures.py` regenerates all 15 PNG/SVG figures and `figure_manifest.json` from live NUMERION runs.
- **Windows 11 Fail-Closed Harness**: `verification/verify_m04_windows.ps1` runs editable (`-e ".[dev,edu]"`), wheel, sdist, Ruff, full pytest, explicit 12/12 Hypothesis JUnit XML, M04 tests, figure generation, all 10 notebooks, and both fail-closed self-tests.
