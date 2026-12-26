import fs from "node:fs";
import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

const SCREENSHOT_DIR = path.resolve("../docs/screenshots");
fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });

const NATIVE_FIXTURE = JSON.parse(
  fs.readFileSync(path.resolve("tests/fixtures/native_numerion_reference.json"), "utf-8"),
) as {
  entryPointsVerified: number;
  tolerances: { scalar_abs: number; scalar_rel: number; residual_abs: number };
  results: Record<string, number | number[]>;
};

function expectClose(actual: number, expected: number, absTol: number, relTol: number, label: string) {
  const diff = Math.abs(actual - expected);
  const bound = Math.max(absTol, relTol * Math.abs(expected));
  expect(diff, `${label}: actual=${actual}, expected=${expected}`).toBeLessThanOrEqual(bound);
}

/** Fails if any visible KaTeX formula shows raw LaTeX command names or a KaTeX error. */
async function expectFormulasRendered(page: Page, label: string) {
  const formulas = page.locator(".katex-html");
  await expect(formulas.first(), `${label}: no formula rendered`).toBeVisible();
  for (const text of await formulas.allTextContents()) {
    expect(text, `${label}: raw LaTeX in formula`).not.toMatch(/frac|quad|times|text|circ|sum|lambda|mathcal|\\/);
  }
  await expect(page.locator(".katex-error"), `${label}: KaTeX error`).toHaveCount(0);
}

test.describe("NUMERION Studio — Real Browser & Pyodide Integration", () => {
  test("Full Pyodide + NUMERION 19-entry-point fixture parity, 6 Labs, All 3 Applied Case Studies, Recovery, Themes & Mobile Lab Checks", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.getByTestId("page-home")).toBeVisible();

    // 1. Initialize Pyodide Web Worker & verify Python >=3.12, NumPy >=2.1,<3.0, NUMERION 0.5.0.dev0
    await page.getByTestId("btn-init-engine").click();
    const badge = page.getByTestId("engine-runtime-badge");
    await expect(badge).toBeVisible({ timeout: 90_000 });
    const badgeText = await badge.textContent();
    expect(badgeText).toContain("Pyodide 0.29.5");
    expect(badgeText).toContain("Py 3.13");
    expect(badgeText).toContain("NumPy 2.2");
    expect(badgeText).toContain("NUMERION 0.5.0.dev0");

    // 2. Verify all 19 NUMERION public entry points field-by-field against independently generated native Python fixture
    await page.getByTestId("nav-docs").click();
    await page.getByTestId("btn-verify-19").click();
    const parityBox = page.getByTestId("verify-19-output");
    await expect(parityBox).toBeVisible({ timeout: 45_000 });
    expect(await parityBox.textContent()).toContain("19/19 entry points executed");
    const preJsonText = await parityBox.locator("pre").textContent();
    expect(preJsonText).toBeTruthy();
    const liveResults = JSON.parse(preJsonText!) as Record<string, number | number[]>;

    const { scalar_abs: absTol, scalar_rel: relTol, residual_abs: resTol } = NATIVE_FIXTURE.tolerances;
    for (const [key, expected] of Object.entries(NATIVE_FIXTURE.results)) {
      const actual = liveResults[key];
      expect(actual, `Missing live result field ${key}`).toBeDefined();
      if (Array.isArray(expected)) {
        expect(Array.isArray(actual)).toBe(true);
        const actualArr = actual as number[];
        expect(actualArr.length).toBe(expected.length);
        for (let i = 0; i < expected.length; i++) {
          expectClose(actualArr[i], expected[i], absTol, relTol, `${key}[${i}]`);
        }
      } else {
        const tol = key.includes("residual") || key.includes("backward") ? resTol : absTol;
        expectClose(actual as number, expected, tol, relTol, key);
      }
    }

    // 3. Lab 01 — Root Finding (NS-D001 step/enclosure diagnostics + FD derivative disclosure + resource limit)
    await page.getByTestId("nav-labs").click();
    await page.getByTestId("btn-run-roots").click();
    const rootsTable = page.getByTestId("roots-results-table");
    await expect(rootsTable).toBeVisible();
    await expect(rootsTable).toContainText("1.41421356237");
    await expect(rootsTable).toContainText("bracket:");
    await expect(rootsTable).toContainText("half-width:");
    await expect(rootsTable).toContainText("enclosure:");
    await expect(rootsTable).toContainText("last |Δx|:");
    await expect(page.locator(".js-plotly-plot").first()).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "02_lab01_roots_dark.png"), fullPage: false });

    // Custom expression with omitted derivative -> verify FD notice and extra evals
    await page.selectOption("#root-preset", "custom");
    await page.fill("#root-expr", "x**2 - 2");
    await page.fill("#root-dexpr", "");
    await page.getByTestId("btn-run-roots").click();
    await expect(page.getByTestId("newton-fd-notice")).toBeVisible();
    await expect(rootsTable).toContainText("FD f-evals");
    await page.selectOption("#root-preset", "sqrt2");

    // Resource limit enforcement check (maxIter = 999 > 500)
    await page.fill("#root-maxiter", "999");
    await page.getByTestId("btn-run-roots").click();
    await expect(page.getByRole("alert")).toContainText("ResourceLimitError");
    await page.fill("#root-maxiter", "60");

    // 4. Lab 02 — Numerical Integration + odd-n Simpson error propagation
    await page.getByTestId("lab-tab-integration").click();
    await page.fill("#quad-n", "15");
    await page.getByTestId("btn-run-integration").click();
    await expect(page.getByTestId("integration-results-table")).toBeVisible();
    await expect(page.getByTestId("integration-results-table")).toContainText("NumerionValidationError");
    await page.fill("#quad-n", "16");
    await page.getByTestId("btn-run-integration").click();
    await expect(page.getByTestId("integration-results-table")).toContainText("2.00001659");

    // 5. Lab 03 — Linear Algebra (Tridiagonal + Singular error demo)
    await page.getByTestId("lab-tab-linalg").click();
    await page.getByTestId("btn-run-linalg").click();
    await expect(page.getByTestId("linalg-metrics")).toBeVisible();
    await page.selectOption("#la-preset", "singular");
    await page.getByTestId("btn-run-linalg").click();
    await expect(page.getByRole("alert")).toContainText("SingularMatrixError");
    await page.selectOption("#la-preset", "hilbert4");
    await page.getByTestId("btn-run-linalg").click();
    await expect(page.getByTestId("linalg-metrics")).toBeVisible();

    // 6. Lab 04 — Interpolation (Runge + Chebyshev + Extrapolation Guard)
    await page.getByTestId("lab-tab-interpolation").click();
    await page.getByTestId("btn-run-interpolation").click();
    await expect(page.getByTestId("interp-metrics")).toContainText("NumerionValidationError");

    // 7. Lab 05 — Differential Equations (NS-D004 full 2D vector errors + Blow-Up Failure Prefix)
    await page.getByTestId("lab-tab-ode").click();
    await page.getByTestId("btn-run-ode").click();
    const odeTable = page.getByTestId("ode-results-table");
    await expect(odeTable).toContainText("COMPLETED");
    await expect(odeTable).toContainText("x(t) Position:");
    await expect(odeTable).toContainText("v(t) Velocity:");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "03_lab05_ode_dark.png"), fullPage: false });
    await page.selectOption("#ode-preset", "blowup_failure");
    await page.getByTestId("btn-run-ode").click();
    await expect(odeTable).toContainText("PREFIX ONLY");

    // 8. Lab 06 — Numerical Stability
    await page.getByTestId("lab-tab-stability").click();
    await page.getByTestId("btn-run-stability").click();
    await expect(page.getByTestId("stability-metrics")).toContainText("UNSTABLE");
    await expect(page.getByTestId("stability-metrics")).toContainText("STABLE");

    // 9. Applied Science — ALL THREE Case Studies (RC + NS-D003 edge cases, Sensor, Thermal)
    await page.getByTestId("nav-applied").click();
    // 9a. RC default (R=1000, C=0.001)
    await page.getByTestId("btn-run-rc").click();
    await expect(page.getByTestId("rc-threshold-note")).toContainText("Threshold Diagnostic (ok)");
    await expect(page.getByTestId("rc-solver-table")).toContainText("STABLE");
    await expect(page.getByTestId("rc-solver-table")).toContainText("Empirical refinement measurement");
    await expect(page.getByTestId("rc-order-note")).toContainText("not proof of asymptotic convergence");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "05_applied_rc_dark.png"), fullPage: false });

    // 9b. RC stiff/unstable reproduction (R=10, C=0.0001)
    await page.fill("#rc-r", "10");
    await page.fill("#rc-c", "0.0001");
    await page.getByTestId("btn-run-rc").click();
    await expect(page.getByTestId("rc-threshold-note")).toContainText("trajectory_unstable_or_unresolved");

    // 9c. RC invalid input reproduction (R=0)
    await page.fill("#rc-r", "0");
    await page.getByTestId("btn-run-rc").click();
    await expect(page.getByRole("alert")).toContainText("NumerionValidationError");

    // 9d. Case Study 02 — Synthetic Sensor Calibration
    await page.getByTestId("tab-case-sensor").click();
    await page.getByTestId("btn-run-sensor").click();
    await expect(page.getByTestId("page-applied")).toContainText("Inverted T(V_obs) via bisect");
    await expect(page.getByTestId("page-applied")).toContainText("NumerionValidationError");
    await expect(page.locator(".js-plotly-plot").first()).toBeVisible();

    // 9e. Case Study 03 — Lumped 4-Node Thermal Network
    await page.getByTestId("tab-case-thermal").click();
    await page.getByTestId("btn-run-thermal").click();
    await expect(page.getByTestId("page-applied")).toContainText("Steady Die Temp");
    await expect(page.getByTestId("page-applied")).toContainText("4000");
    await expect(page.locator(".js-plotly-plot").first()).toBeVisible();

    // 10. Benchmarks & Academy
    await page.getByTestId("nav-benchmarks").click();
    await expect(page.getByTestId("benchmarks-table")).toContainText("gaussian_solve_rhs1_n512");
    await page.getByTestId("nav-academy").click();
    await expect(page.getByTestId("page-academy")).toContainText("learning/exercises/EXERCISES.md");

    // 11. Worker Termination & Recovery + Re-execution
    await page.getByTestId("btn-recover-worker").click();
    await expect(page.getByTestId("engine-status-detail")).toContainText("terminated and reset");
    await page.getByTestId("nav-labs").click();
    await page.getByTestId("lab-tab-roots").click();
    await page.getByTestId("btn-run-roots").click();
    await expect(page.getByTestId("roots-results-table")).toContainText("1.41421356237", { timeout: 90_000 });

    // 12. Theme Toggle + Browser Refresh Persistence + Keyboard Navigation
    await page.getByTestId("btn-theme-toggle").click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, "06_lab01_roots_light.png"), fullPage: false });
    await page.reload();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    await page.keyboard.press("Tab");
    const focusedTag = await page.evaluate(() => document.activeElement?.tagName);
    expect(focusedTag).toBeTruthy();

    // 13. Mobile Responsive Layout (390×844) — Home Page AND Laboratory Controls & Plots
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByTestId("nav-home").click();
    const homeOverflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(homeOverflow).toBeLessThanOrEqual(2);

    await page.getByTestId("nav-labs").click();
    await expect(page.getByTestId("btn-run-roots")).toBeVisible();
    await page.getByTestId("btn-run-roots").click();
    await expect(page.getByTestId("roots-results-table")).toBeVisible({ timeout: 90_000 });
    await expect(page.locator(".js-plotly-plot").first()).toBeVisible();
    const labOverflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(labOverflow).toBeLessThanOrEqual(2);
  });

  test("Every formula renders without raw LaTeX command names", async ({ page }) => {
    await page.goto("/");
    await expectFormulasRendered(page, "home");
    await page.getByTestId("nav-labs").click();
    for (const lab of ["roots", "integration", "linalg", "interpolation", "ode", "stability"]) {
      await page.getByTestId(`lab-tab-${lab}`).click();
      await expectFormulasRendered(page, lab);
    }
    await page.getByTestId("nav-applied").click();
    await expectFormulasRendered(page, "applied-rc");
    await expect(page.locator(".katex-html .mfrac")).toHaveCount(3);
    await page.getByTestId("tab-case-sensor").click();
    await expectFormulasRendered(page, "applied-sensor");
    await page.getByTestId("tab-case-thermal").click();
    await expectFormulasRendered(page, "applied-thermal");
    await page.getByTestId("nav-academy").click();
    await expectFormulasRendered(page, "academy");
  });
});
