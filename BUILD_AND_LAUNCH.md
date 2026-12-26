# NUMERION & NUMERION Studio — Build and Launch Instructions

## Prerequisites

- **Python Library:** Python `>= 3.12` (native M05-R2 verification ran on Windows 11 with Python `3.13.17` and NumPy `2.5.5`), `pip`, `numpy >= 2.1, < 3.0`.
- **NUMERION Studio:** Node.js `>= 20` (verified locally on `v24.11.1`), `npm >= 10` (verified locally on `11.6.2`).
- **Browser E2E Tests:** Playwright Chromium (installed via `npx playwright install chromium`).

---

## 1. Python Library Setup & Verification

From the repository root (`NUMERION/`):

```bash
python -m pip install -e ".[dev,verify,edu]"
ruff check src tests examples experiments benchmarks
pytest -q
```

For runtime-only installation (NumPy only):

```bash
python -m pip install -e .
```

---

## 2. NUMERION Studio Local Development

From `NUMERION/studio/`:

```bash
npm ci
npm run dev
```

Open the local Vite URL printed in the terminal (default `http://localhost:5173`). Click **Initialize Python Engine** (or run any laboratory) to boot the Pyodide `0.29.5` Web Worker (Python `3.13.2`, NumPy `2.2.5`) and install the bundled frozen wheel (`public/wheels/numerion-0.5.0.dev0-py3-none-any.whl`).

---

## 3. Production Builds (Root & GitHub Pages Subpath)

### Root-Level Static Hosting (Vercel / Local Preview)

```bash
cd studio
npm run typecheck
npm test
npm run build
npm run preview
```

### Subpath Static Hosting (GitHub Pages `/NUMERION/`)

```bash
cd studio
# Linux / macOS:
VITE_BASE_PATH=/NUMERION/ npm run build
# Windows PowerShell:
$env:VITE_BASE_PATH='/NUMERION/'; npm run build
```

---

## 4. Verification Suites

### Pyodide Compatibility & Bridge Regressions

```bash
cd studio
node scripts/verify_pyodide_compat.mjs
node scripts/verify_bridge_regressions.mjs
```

Verifies Pyodide `0.29.5` (Python `3.13.2`, NumPy `2.2.5`), all 19 public NUMERION entry points field-by-field against `tests/fixtures/native_numerion_reference.json`, root trace `step_or_enclosure` diagnostics, ODE 2D vector $\ell_2$/$\ell_\infty$ errors, and all 5 Applied RC edge-case reproductions.

### Unit Tests (Vitest)

```bash
cd studio
npm test
```

### Real-Browser E2E Suite (Playwright)

```bash
cd studio
npm run build
npm run test:e2e
```

`npm run test:e2e` invokes `scripts/run_e2e.mjs`, which serves `studio/dist` via Vite's programmatic preview API for clean cross-platform teardown and writes `studio/test-results/playwright-report.json`.
