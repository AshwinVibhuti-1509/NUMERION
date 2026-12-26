# NUMERION Studio — Static Hosting & Deployment Preparation

> **Publication Status:** The Studio is deployed on Vercel at https://numerion-studio.vercel.app (project `numerion-studio`) as a development preview. The GitHub Pages workflow is prepared and its `/NUMERION/` build is verified, but it has not been deployed.

NUMERION Studio is a static single-page application (React 19 + TypeScript + Vite) that runs the unmodified, frozen Python wheel (`numerion-0.5.0.dev0-py3-none-any.whl`) inside a dedicated browser Web Worker via Pyodide WebAssembly (`pyodide@0.29.5`, Python `3.13.2`, NumPy `2.2.5`).

---

## 1. Verified Production Build Layouts

Both target hosting layouts were built and inspected locally:

1. **Root-Level Static Hosting (`VITE_BASE_PATH=/`, Vercel):**
   - `dist/index.html` resolves `/assets/index-*.js` and `/assets/index-*.css`.
   - Dedicated Web Worker emitted at `dist/assets/numerion.worker-*.js`.
   - Frozen wheel copied verbatim to `dist/wheels/numerion-0.5.0.dev0-py3-none-any.whl` and resolved via `import.meta.env.BASE_URL`.
2. **Subpath Static Hosting (`VITE_BASE_PATH=/NUMERION/`, GitHub Pages):**
   - `dist/index.html` resolves `/NUMERION/assets/index-*.js` and `/NUMERION/assets/index-*.css`.
   - Dedicated Web Worker emitted at `dist/assets/numerion.worker-*.js` and resolved relative to `import.meta.url`.
   - Frozen wheel copied verbatim to `dist/wheels/numerion-0.5.0.dev0-py3-none-any.whl` and resolved to `/NUMERION/wheels/numerion-0.5.0.dev0-py3-none-any.whl` via `import.meta.env.BASE_URL`.

---

## 2. Offline vs. CDN Runtime Disclosure

**Important:** The default Studio build loads the Pyodide WebAssembly runtime and NumPy `2.2.5` wheel from the official jsDelivr Pyodide CDN (`v0.29.5/full/`). Therefore:

- **Default build does NOT support full offline execution** on first launch; internet access is required to fetch Pyodide and NumPy into the browser cache.
- **Self-hosted / air-gapped deployment:** To operate completely offline, host the Pyodide `0.29.5` full distribution (`pyodide.mjs`, `pyodide.asm.wasm`, `python_stdlib.zip`, `numpy-*.whl`, `pyodide-lock.json`) on your static server and pass `VITE_PYODIDE_INDEX_URL=/pyodide/` at build time.

---

## 3. GitHub Pages Deployment

A manual, opt-in workflow is provided at `.github/workflows/deploy-studio.yml` (targeting repository name `NUMERION`):

1. Push the repository to GitHub (e.g. `https://github.com/<owner>/NUMERION`).
2. In **Settings → Pages**, set **Build and deployment → Source** to **GitHub Actions**.
3. Trigger **Actions → Deploy NUMERION Studio to GitHub Pages → Run workflow**.
4. The workflow runs `npm run typecheck`, `npm test`, and `VITE_BASE_PATH=/NUMERION/ npm run build`, copies `dist/index.html` to `dist/404.html` for SPA fallback, and publishes `studio/dist`.

---

## 4. Vercel Deployment

A static configuration is provided at `studio/vercel.json`:

1. Import the `NUMERION` repository in Vercel.
2. Set **Root Directory** to `studio`.
3. Leave **Framework Preset** as `Vite`, **Install Command** as `npm ci`, **Build Command** as `npm run build`, and **Output Directory** as `dist` (all declared in `studio/vercel.json`).
4. Ensure `VITE_BASE_PATH` is unset (defaults to `/`).
5. `studio/vercel.json` configures SPA rewrites while excluding `/assets/*` and `/wheels/*` so the frozen `.whl` binary is served directly with immutable caching.
