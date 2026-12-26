# NUMERION Studio Verification Report (`NU-STUDIO-M01-R1`)

**Scope Notice:** This report records verification of **NUMERION Studio** (`1.0.0-preview.1`, revision `R1`) and its Pyodide Web Worker integration against the frozen `NUMERION` (`0.5.0.dev0`) wheel. It is distinct from NUMERION Python library release verification (`NUMERION-M05-R2`), whose partial verification limitations remain unchanged and are documented in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). Sections 1–3 record the `R1` handoff verification; section 4 records the later publication run.

## 1. Verification Environments

- **Host Machine:** Windows 11, Node `v24.11.1`, npm `11.6.2`, Git `2.54.0`, Playwright Chromium `161.0.8219.4`
- **Native Python Reference Environment (M05-R2 & Fixture Generation):** Python `3.13.17`, NumPy `2.5.5` (M05-R2 suite: `289 passed, 0 failed, 1 skipped` across `290` tests)
- **Browser Pyodide Runtime:** Pyodide `0.29.5` (Python `3.13.2`, NumPy `2.2.5`)
- **Authoritative NUMERION Wheel:** `numerion-0.5.0.dev0-py3-none-any.whl` (`53,363` bytes, SHA-256 `c1227fbed0409d9720c6b1026bb27ae6270669e7d4c83328128c0e258ff2e129`)

## 2. Gate-by-Gate Verification Summary

| Gate | Command / Script | Status | Evidence & Observed Outcome |
| :--- | :--- | :---: | :--- |
| **Gate 1: Pyodide Compatibility** | `node scripts/verify_pyodide_compat.mjs` | **PASS** | Pyodide `0.29.5`, Python `3.13.2`, NumPy `2.2.5`, NUMERION `0.5.0.dev0`, **19/19** public entry points verified. Evidence: `studio/test-results/pyodide_compat_report.json`. |
| **Gate 2: Bridge Regressions & Native Fixture Parity** | `node scripts/verify_bridge_regressions.mjs` | **PASS** | All `17` result fields across all `19` NUMERION entry points matched `studio/tests/fixtures/native_numerion_reference.json` within justified IEEE-754 tolerances; verified `NS-D001` (`step_or_enclosure` + FD eval separation), `NS-D003` (all 5 RC reproductions), and `NS-D004` (harmonic oscillator 2D vector $\ell_2$/$\ell_\infty$ errors). Evidence: `studio/test-results/bridge_regression_report.json`. |
| **Gate 3: TypeScript Typecheck** | `npm run typecheck` | **PASS** | `tsc --noEmit` exited with code `0` and `0` errors. |
| **Gate 4: Unit Tests (Vitest)** | `npx vitest run --reporter=json --outputFile=test-results/vitest-report.json` | **PASS** | **10/10** tests passed (`0` failed): 6 expression/resource-limit validation tests (`validation.test.ts`) + 4 `NumerionWorkerManager` lifecycle reliability tests (`workerManager.test.ts` covering CDN failure, init timeout, init cancellation, retry, mid-run crash, and stale-worker isolation). Evidence: `studio/test-results/vitest-report.json`. |
| **Gate 5: Production Builds (Root & Subpath)** | `VITE_BASE_PATH=/ npm run build` & `VITE_BASE_PATH=/NUMERION/ npm run build` | **PASS** | Root build (`7.85s`) and `/NUMERION/` subpath build (`7.70s`) both succeeded (`exit_code: 0`), emitting `dist/assets/numerion.worker-*.js` and `dist/wheels/numerion-0.5.0.dev0-py3-none-any.whl` with correct base-path asset references. |
| **Gate 6: Real-Browser E2E (Playwright)** | `npm run test:e2e` (`scripts/run_e2e.mjs`) | **PASS** | Exited cleanly with `exit_code: 0` (`1 passed (19.8s)`) on Windows 11 with zero server-teardown hang; complete sanitized machine-readable report written to `studio/test-results/playwright-report.json`. |
| **Gate 7: Frozen Core & Archive Audit** | `pack_studio_handoff.py` | **PASS** | All **10/10** frozen M03-R2 computational files byte-identical; bundled wheel SHA-256 verified; `MANIFEST.txt` included in `SHA256SUMS.txt`; zero machine caches or local user paths in public evidence. |

## 3. Real-Browser Playwright E2E Coverage Verified

The real-browser Playwright integration suite (`studio/tests/e2e/studio.spec.ts`) verified:

1. **Live Pyodide + NUMERION Runtime Boot:** Confirmed `Pyodide 0.29.5`, `Py 3.13`, `NumPy 2.2`, `NUMERION 0.5.0.dev0`.
2. **Full 19-Entry-Point Native Fixture Comparison:** Parsed live JSON output from `verify-19-output` and compared all `17` result fields against independently generated native Python fixtures (`studio/tests/fixtures/native_numerion_reference.json`) using justified IEEE-754 tolerances (`1e-12` abs / `1e-11` rel / `1e-14` residual).
3. **Lab 01 — Root Finding (`NS-D001`):** Verified non-null `step_or_enclosure`, bisection `bracket`, `half-width`, and `enclosure`, Newton/Secant `last |Δx|`, custom omitted-derivative finite-difference notice (`FD f-evals`), and `ResourceLimitError` (`maxIter = 999 > 500`).
4. **Labs 02, 03, 04, 06:** Verified odd-$n$ Simpson `NumerionValidationError`, `SingularMatrixError`, Hilbert conditioning, extrapolation `NumerionValidationError`, and Dahlquist `UNSTABLE`/`STABLE` transitions.
5. **Lab 05 — Differential Equations (`NS-D004`):** Verified harmonic oscillator full 2D vector $\ell_2$ and per-component `[x(t) Position, v(t) Velocity]` error reporting plus blow-up `PREFIX ONLY`.
6. **All Three Applied Science Case Studies (`NS-D003` + `NS-D005`):**
   - **RC Circuit:** Verified default stable run (`Threshold Diagnostic (ok)`), stiff/unstable run (`R=10, C=0.0001` → `trajectory_unstable_or_unresolved`), and invalid zero-resistance run (`R=0` → `NumerionValidationError`).
   - **Synthetic Sensor Calibration:** Verified `bisect` inversion, `NumerionValidationError` extrapolation guard, and rendered Plotly calibration curves.
   - **Lumped 4-Node Thermal Network:** Verified steady-state die temperature, RK4 `4000` RHS evaluations, and rendered Plotly transient curves.
7. **Benchmarks, Academy, Worker Recovery, Themes & Mobile Lab Checks:** Verified `gaussian_solve_rhs1_n512` omission, `learning/exercises/EXERCISES.md`, worker termination/recovery + re-execution, Light/Dark theme persistence across reload, keyboard Tab focus, and `390×844` mobile zero horizontal overflow on **both** the Home page and active Laboratory controls & Plotly plots.

## 4. Publication Verification (`v0.5.0-preview.1`, 2026-12-27)

Run after the corrections listed in [CHANGELOG.md](CHANGELOG.md), on source commit `99e97683c44fd2cc2c0d9d59b7255aa6377e4be3`. The JSON files in `studio/test-results/` come from the later `v0.5.0-preview.2` local run in section 5.

| Check | Where | Result |
| :--- | :--- | :--- |
| TypeScript typecheck and production build | Local | Passed |
| Vitest | Local | `12/12` passed, including 2 new worker-initialization recovery tests that fail on the `R1` source |
| Pyodide compatibility and bridge regressions | Local | Passed |
| Playwright E2E | Local | `1 passed` |
| Ruff and pytest | Local (Windows 11, Python `3.13.17`, NumPy `2.5.5`) | `289 passed, 1 skipped` |
| [GitHub Actions run 51995560446](https://github.com/AshwinVibhuti-1509/NUMERION/actions/runs/51995560446) | Ubuntu | All 3 jobs passed: Python `3.12` and `3.13` (`290 passed` each, NumPy `2.5.5`) and Studio |
| Playwright E2E against https://numerion-studio.vercel.app | Live | `1 passed`: Pyodide `0.29.5` started, 19/19 entry points matched the native fixture |
| Wheel served by the live site | Live | SHA-256 `c1227fbed0409d9720c6b1026bb27ae6270669e7d4c83328128c0e258ff2e129`, unchanged |

These results do not close any open M05-R2 library release-verification gate.

## 5. Formula Fix Verification (`v0.5.0-preview.2`, 2026-12-27)

Run on source commit `acaba20dd5789a4e12c1bc33f7b1369e410cc722`, which corrects three Applied Science formulas and adds a formula-rendering test that fails on the previous source.

| Check | Where | Result |
| :--- | :--- | :--- |
| Typecheck, build, Vitest, Pyodide compatibility, bridge regressions | Local | Passed (Vitest `12/12`) |
| Ruff and pytest | Local | `289 passed, 1 skipped` |
| Playwright E2E | Local and live (https://numerion-studio.vercel.app) | `2 passed` in each |
| [GitHub Actions run 51997249649](https://github.com/AshwinVibhuti-1509/NUMERION/actions/runs/51997249649) | Ubuntu | All 3 jobs passed |

These results do not close any open M05-R2 library release-verification gate.
