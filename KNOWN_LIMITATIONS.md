# NUMERION & NUMERION Studio — Known Limitations & Scope Boundaries

## 1. Pre-1.0 Release Status

NUMERION is at development version **`0.5.0-dev`** (PEP 440 `0.5.0.dev0`), and NUMERION Studio is at preview version **`1.0.0-preview.1`** (`NU-STUDIO-M01-R1`). **Neither the Python library nor the Studio is certified as a 1.0 production release.**

---

## 2. Retained M05-R2 Python Library Verification Limitations

The following M05-R2 release-engineering limitations remain open and are explicitly preserved without claiming closure:

1. **Multi-Version & Multi-OS Compatibility Matrix:** Native Windows 11 M05-R2 verification ran on **Python `3.13.17`** and **NumPy `2.5.5`** (`289 passed, 0 failed, 1 skipped` across `290` tests). **Python `3.12` (`M05-G25`)**, **NumPy `2.1.x` (`M05-G27`)**, and Linux/macOS native runs were **not executed** as part of M05-R2 verification, and those gates remain open. Separately, after publication, [GitHub Actions](https://github.com/AshwinVibhuti-1509/NUMERION/actions/runs/51995560446) ran Ruff and pytest on Ubuntu with Python `3.12` and `3.13` (`290 passed` on each, both with NumPy `2.5.5`). That run is supporting evidence only: it does not re-run the M05-R2 release procedure, does not cover NumPy `2.1.x` or macOS, and does not close `M05-G25` or `M05-G27`.
2. **OS-Level Network Denial (`M05-G28`):** Static audit confirmed zero network calls inside `src/numerion/`, but OS-level network-isolation execution remains `NOT EXECUTED` on the Windows 11 development host.
3. **Benchmark Workload Omission (`gaussian_solve_rhs1_n512`):** In the measured M05-R2 benchmark record (`benchmarks/benchmark_results_r2.json` and `studio/src/data/benchmark_results_r2.json`), the $n = 512$ single-RHS dense Gaussian elimination workload was **not executed** due to runtime budget constraints and is explicitly disclosed as omitted rather than interpolated or estimated (`80` executed / `1` omitted).
4. **Educational Scope Boundaries:** NUMERION intentionally omits adaptive-step ODE solvers, implicit/stiff integrators, built-in ODE event detection, sparse matrix solvers, iterative linear solvers, and arbitrary-precision arithmetic.
5. **Non-Certification Notice:** Applied science case studies (RC Circuit, Synthetic Sensor Calibration, Lumped 4-Node Thermal Network) are idealized educational demonstrations and are **not** certified for safety-critical, hardware-qualification, or regulatory engineering design.

---

## 3. NUMERION Studio Browser Runtime Limitations

1. **Runtime Stack Distinction:** NUMERION Studio executes the unmodified `numerion-0.5.0.dev0-py3-none-any.whl` inside **Pyodide `0.29.5`** (**Python `3.13.2`**, **NumPy `2.2.5`**), which is distinct from the native Windows 11 Python `3.13.17` / NumPy `2.5.5` environment.
2. **CDN Dependency (Not Fully Offline by Default):** By default, NUMERION Studio loads the Pyodide `0.29.5` WebAssembly runtime and NumPy `2.2.5` wheel from the jsDelivr CDN (`v0.29.5/full/`). First-time launch requires internet connectivity. Full offline / air-gapped operation is **not claimed** for the default build and requires self-hosting the Pyodide `0.29.5` distribution and setting `VITE_PYODIDE_INDEX_URL` (see `docs/DEPLOYMENT.md`).
3. **No Arbitrary Code Execution:** By design, NUMERION Studio does not accept arbitrary user Python or JavaScript code (`eval`/`exec` are disabled). Custom expressions in Labs 01–02 pass through a strict AST whitelist.
4. **Explicit Browser Resource Limits (`studio/src/engine/limits.ts`):**
   - Root finding: `maxIter` in `[1, 500]`
   - Numerical integration (quadrature): subintervals `n` in `[2, 4000]`
   - Dense linear algebra: dimension `n` in `[2, 8]` (UI editor) / `[2, 12]` (worker API)
   - Polynomial interpolation: node count `n` in `[2, 35]`
   - Fixed-step ODE integration: `nSteps` in `[1, 4000]`
   - Worker initialization timeout: `90` seconds (`90,000 ms`)
   - Worker computation timeout: `30` seconds (`30,000 ms`)
5. **Sampled Visual Contours vs. Exact Boundaries (Lab 06):** In Lab 06 (Numerical Stability), the 2D complex-plane contours of $|R_1(z)|, |R_2(z)|, |R_4(z)|$ are rendered on a sampled $91 \times 91$ grid for visual exploration and are explicitly labeled as sampled approximations distinct from the exact analytical real-axis bounds ($-2.0$, $-2.0$, and $-2.7852935634052817$).
6. **Preview Deployment Only:** The Studio is deployed at https://numerion-studio.vercel.app as a development preview with no availability guarantee. The GitHub Pages workflow (`/NUMERION/`) is build-verified but has not been deployed.
7. **Observed Orders (RC Circuit):** Reported orders are empirical refinement measurements on specific grids for one problem, not proof of asymptotic convergence.
