# NUMERION & NUMERION Studio

**NUMERION** (`0.5.0-dev` / PEP 440 `0.5.0.dev0`) is an educational numerical methods and scientific computation library in pure Python + NumPy, paired with **NUMERION Studio** (`1.0.0-preview.1`) — an interactive, browser-based scientific laboratory that executes the actual frozen NUMERION Python wheel inside a dedicated Pyodide Web Worker.

**Live application:** [numerion-studio.vercel.app](https://numerion-studio.vercel.app) (development preview; the first run downloads the Pyodide runtime from the jsDelivr CDN)

> **Development Status:** The 10-file NUMERION numerical core is accepted and frozen (byte-identical to `NUMERION-M03-R2`). M05-R2 library release verification remains partial (see [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)); passing [GitHub Actions CI](https://github.com/AshwinVibhuti-1509/NUMERION/actions/runs/51995560446) does not close its open gates. NUMERION is **not** a 1.0 production release and is not a replacement for NumPy, SciPy, or certified engineering solver suites.

![NUMERION Studio Home (Dark Theme)](docs/screenshots/01_home_dark.png)

---

## Architecture

NUMERION Studio does **not** rewrite numerical algorithms in JavaScript. Every solver trace, quadrature integral, pivoted LU factorization, barycentric interpolation curve, ODE trajectory, and stability experiment runs directly through the frozen `numerion-0.5.0.dev0-py3-none-any.whl` distribution inside an isolated Web Worker managed with finite timeouts, generation guards, and hard termination/recovery.

```mermaid
flowchart TB
  subgraph BrowserMain["Browser Main Thread (React 19 + TypeScript + Plotly.js + KaTeX)"]
    UI["Laboratories · Applied Science · Academy · Benchmarks"]
    Val["Client Input & Resource-Limit Validator<br/>(quad ≤ 4000, interp ≤ 35, ODE ≤ 4000, iter ≤ 500)"]
    Mgr["NumerionWorkerManager<br/>(90s init timeout · 30s exec timeout · generation guard · terminate/recover)"]
    UI --> Val --> Mgr
  end

  subgraph WorkerThread["Dedicated Web Worker (numerion.worker.ts)"]
    Pyodide["Pyodide 0.29.5 WASM Runtime<br/>(Python 3.13.2 + NumPy 2.2.5 via CDN or VITE_PYODIDE_INDEX_URL)"]
    Bridge["Strict AST Expression Bridge (no eval/exec)<br/>(studioBridgePython.ts)"]
    Wheel["Frozen NUMERION Wheel (SHA-256 verified)<br/>numerion-0.5.0.dev0-py3-none-any.whl (10 frozen files)"]
    Pyodide --> Bridge --> Wheel
  end

  Mgr <-->|"Typed JSON messages"| WorkerThread
```

- **Strict Execution Boundary:** No arbitrary user Python or JavaScript code execution (`eval`/`exec` are disabled). Custom math expressions pass through a strict AST whitelist.
- **Explicit Distinction of Outputs:** Analytical reference curves and sampled comparison plots are clearly labeled separately from NUMERION solver outputs.
- **Runtime Transparency:** Default builds load Pyodide `0.29.5` and NumPy `2.2.5` from jsDelivr CDN while serving the frozen NUMERION wheel from static origin. Full offline browser execution is **not claimed** unless Pyodide assets are self-hosted via `VITE_PYODIDE_INDEX_URL`.

---

## Interactive Laboratories (NUMERION Studio)

| Lab | Domain | Key NUMERION Algorithms | Interactive Capabilities |
| :--- | :--- | :--- | :--- |
| **Lab 01** | Root Finding | `bisect`, `newton`, `secant` | Preset & safe custom expressions, exact `RootTraceEntry.step_or_enclosure`, bisection `bracket` / `bracket_half_width` / `candidate_enclosure`, explicit finite-difference Newton derivative eval disclosure |
| **Lab 02** | Numerical Integration | `trapezoidal`, `simpson` | Smooth & nonsmooth integrands, panel refinement (`n ≤ 4000`), empirical convergence order, odd-$n$ Simpson `NumerionValidationError` |
| **Lab 03** | Linear Algebra | `lu_factor`, `lu_solve`, `gaussian_solve`, `forward_substitute`, `backward_substitute` | Pivoted $PA \approx LU$ (up to IEEE-754 rounding), Hilbert ill-conditioning, residual & `normalized_backward_error`, `SingularMatrixError` handling |
| **Lab 04** | Interpolation | `BarycentricInterpolator` | Equispaced vs. Chebyshev-Lobatto nodes (`n ≤ 35`), Runge phenomenon, domain-enforced extrapolation `NumerionValidationError` |
| **Lab 05** | Differential Equations | `euler`, `rk2`, `rk4` | Harmonic oscillator with full 2D vector $\ell_2$ / $\ell_\infty$ & per-component `[x(t), v(t)]` errors, exponential decay, Lotka-Volterra, nonlinear blow-up valid-prefix recovery |
| **Lab 06** | Numerical Stability | `euler`, `rk2`, `rk4` | Sampled Dahlquist stability contours vs. exact real-axis bounds ($-2.0$, $-2.0$, $-2.7853$), live `STABLE` / `UNSTABLE` indicators |

| Root Finding (Dark Theme) | Root Finding (Warm Light Theme) |
| :---: | :---: |
| ![Lab 01 Root Finding Dark](docs/screenshots/02_lab01_roots_dark.png) | ![Lab 01 Root Finding Light](docs/screenshots/06_lab01_roots_light.png) |

| Applied Science — RC Circuit | Numerical Stability |
| :---: | :---: |
| ![Applied Science RC Circuit](docs/screenshots/05_applied_rc_dark.png) | ![Lab 06 Numerical Stability](docs/screenshots/04_lab06_stability_dark.png) |

---

## Applied Science Case Studies

All three accepted case studies run live in NUMERION Studio and as standalone Python scripts (educational models only — not certified for physical design or safety-critical engineering):

1. **Idealized RC Capacitor Discharge** ([examples/case_study_rc_circuit.py](examples/case_study_rc_circuit.py)) — Combines `euler`/`rk2`/`rk4` on per-solver returned time grids, stability-gated observed orders (empirical refinement measurements, not proof of asymptotic convergence), local sign-changing bracket threshold inversion (`BarycentricInterpolator` + `bisect`) with analytical error disclosure, and `trapezoidal`/`simpson` energy integration.
2. **Synthetic Thermal Sensor Calibration** ([examples/case_study_sensor_calibration.py](examples/case_study_sensor_calibration.py)) — Models calibration curves via `BarycentricInterpolator`, bracketed inversion via `bisect`, and noisy-interpolation edge amplification.
3. **Lumped 4-Node Thermal Conductance Network** ([examples/case_study_thermal_network.py](examples/case_study_thermal_network.py)) — Pairs reusable `lu_factor`/`lu_solve` steady-state solutions with `rk4` transient warm-up trajectories.

---

## Python Numerical Method Inventory (19 Public Entry Points)

All computational code lives in the frozen core under `src/numerion/` (`numpy>=2.1,<3.0`, Python `>=3.12`):

| Module | Public Entry Points | Result / Diagnostic Types |
| :--- | :--- | :--- |
| `numerion.roots` | `bisect`, `newton`, `secant` | `RootResult`, `BisectionResult`, `RootTraceEntry`, `TerminationReason` |
| `numerion.integration` | `trapezoidal`, `simpson` | `QuadratureResult` |
| `numerion.linalg` | `lu_factor`, `forward_substitute`, `backward_substitute`, `lu_solve`, `gaussian_solve` | `LUFactorization`, `LinearSolveResult` |
| `numerion.interpolation` | `BarycentricInterpolator` | `.nodes`, `.values`, `.weights`, `.domain` |
| `numerion.ode` | `euler`, `rk2`, `rk4` | `ODEResult`, `ODETerminationReason` |
| `numerion.analysis` | `absolute_error`, `relative_error`, `estimate_convergence_order`, `residual`, `normalized_backward_error` | Scalar / `np.ndarray` / `tuple` |

Full audited signatures and error contracts are documented in [docs/API_REFERENCE.md](docs/API_REFERENCE.md).

---

## Academy & Scientific Studio Notebooks

Ten independently executable Jupyter notebooks are preserved under `experiments/m04/notebooks/` (indexed in the Studio Academy view alongside `learning/exercises/EXERCISES.md`):

| # | Notebook | Topic |
| :-: | :--- | :--- |
| 00 | [00_welcome.ipynb](experiments/m04/notebooks/00_welcome.ipynb) | Library scope, top-level API tour, structured failure semantics |
| 01 | [01_root_finding.ipynb](experiments/m04/notebooks/01_root_finding.ipynb) | Bisection, Newton, Secant, traces, evaluation budgets |
| 02 | [02_numerical_integration.ipynb](experiments/m04/notebooks/02_numerical_integration.ipynb) | Trapezoidal vs. Simpson, smooth vs. nonsmooth convergence |
| 03 | [03_linear_algebra.ipynb](experiments/m04/notebooks/03_linear_algebra.ipynb) | Pivoted $PA \approx LU$, LU reuse, Hilbert conditioning |
| 04 | [04_interpolation.ipynb](experiments/m04/notebooks/04_interpolation.ipynb) | Barycentric interpolation, Runge phenomenon, Chebyshev nodes |
| 05 | [05_differential_equations.ipynb](experiments/m04/notebooks/05_differential_equations.ipynb) | Euler, RK2, RK4, harmonic oscillator, valid-prefix blow-up |
| 06 | [06_numerical_stability.ipynb](experiments/m04/notebooks/06_numerical_stability.ipynb) | Dahlquist stability regions, equal evaluation budgets |
| 07 | [07_rc_circuit.ipynb](experiments/m04/notebooks/07_rc_circuit.ipynb) | Case Study 01: Idealized RC discharge |
| 08 | [08_sensor_calibration.ipynb](experiments/m04/notebooks/08_sensor_calibration.ipynb) | Case Study 02: Synthetic sensor calibration |
| 09 | [09_thermal_network.ipynb](experiments/m04/notebooks/09_thermal_network.ipynb) | Case Study 03: Lumped 4-node thermal network |

---

## Quick Start

### 1. Launch NUMERION Studio Locally (Node.js ≥ 20)

```bash
cd studio
npm ci
npm run dev
```

Build and run all Studio verification suites:

```bash
cd studio
npm run typecheck
npm test
node scripts/verify_pyodide_compat.mjs
node scripts/verify_bridge_regressions.mjs
npm run build
npm run test:e2e
```

### 2. Install & Test the NUMERION Python Library Locally (Python ≥ 3.12)

NUMERION `0.5.0.dev0` is an unpublished local development distribution (not hosted on PyPI):

```bash
python -m venv .venv
# Windows: .venv\Scripts\python.exe -m pip install -e ".[dev,verify,edu]"
# Linux/macOS: .venv/bin/python -m pip install -e ".[dev,verify,edu]"
ruff check src tests examples experiments benchmarks
pytest -q
```

See [BUILD_AND_LAUNCH.md](BUILD_AND_LAUNCH.md) for subpath builds and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for GitHub Pages and Vercel configuration.

---

## Verification, Source Preservation & Known Limitations

- **Source Preservation:** All 10 frozen M03-R2 computational files in `src/numerion/` remain byte-identical, and `studio/public/wheels/numerion-0.5.0.dev0-py3-none-any.whl` matches the authoritative M05-R2 wheel SHA-256. See [SOURCE_PRESERVATION_REPORT.md](SOURCE_PRESERVATION_REPORT.md).
- **Studio Verification (`NU-STUDIO-M01-R1`):** Pyodide `0.29.5` (Python `3.13.2`, NumPy `2.2.5`) compatibility, native-fixture parity across all 19 entry points, Vitest (`12/12`), root & `/NUMERION/` builds, and real-browser Playwright E2E, run both locally and against the live deployment, are documented in [STUDIO_VERIFICATION_REPORT.md](STUDIO_VERIFICATION_REPORT.md).
- **Known Limitations:** Retained M05-R2 Python verification gaps (Python `3.12`, NumPy `2.1.x`, OS-level network denial, `gaussian_solve_rhs1_n512` omission), the default CDN dependency, and the scope of the remote CI runs are disclosed in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) and [LIMITATIONS.md](LIMITATIONS.md).
- **AI Assistance Disclosure:** See [AI_DISCLOSURE.md](AI_DISCLOSURE.md).

## License

MIT License — see [LICENSE](LICENSE).
