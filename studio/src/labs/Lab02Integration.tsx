import { useState } from "react";
import { DiagnosticBanner } from "../components/DiagnosticBanner";
import { MathFormula } from "../components/MathFormula";
import { SciPlot } from "../components/SciPlot";
import { downloadCsv, downloadJson } from "../engine/export";
import { STUDIO_LIMITS } from "../engine/limits";
import type { IntegrationLabResult, NumerionDiagnosticError, ThemeMode } from "../engine/types";
import {
  validateFiniteNumber,
  validateIntegerRange,
  validateSafeMathExpression,
} from "../engine/validation";
import { workerManager } from "../engine/workerManager";

const PRESETS = [
  { id: "sin_x", label: "sin(x) on [0, π] (Exact = 2)", a: 0, b: Math.PI, n: 16, tex: "\\int_a^b \\sin(x)\\,dx" },
  { id: "exp_x", label: "exp(x) on [0, 1] (Exact = e−1)", a: 0, b: 1, n: 16, tex: "\\int_a^b e^x\\,dx" },
  { id: "poly_cubic", label: "x³ − 2x + 1 (Simpson exact)", a: 0, b: 2, n: 10, tex: "\\int_a^b (x^3 - 2x + 1)\\,dx" },
  { id: "runge", label: "1 / (1 + 25x²) on [−1, 1]", a: -1, b: 1, n: 20, tex: "\\int_{-1}^{1} \\frac{1}{1+25x^2}\\,dx" },
  { id: "custom", label: "Custom Safe Integrand", a: 0, b: 1, n: 16, tex: "\\int_a^b f(x)\\,dx" },
];

export function Lab02Integration({ theme }: { theme: ThemeMode }) {
  const [presetId, setPresetId] = useState("sin_x");
  const [expr, setExpr] = useState("sin(x)");
  const [a, setA] = useState(0);
  const [b, setB] = useState(Number(Math.PI.toFixed(6)));
  const [n, setN] = useState(16);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<NumerionDiagnosticError | null>(null);
  const [result, setResult] = useState<IntegrationLabResult | null>(null);

  const selectPreset = (id: string) => {
    setPresetId(id);
    const p = PRESETS.find((x) => x.id === id);
    if (p) {
      setA(p.a);
      setB(Number(p.b.toFixed(6)));
      setN(p.n);
    }
  };

  const runComputation = async () => {
    setError(null);
    if (presetId === "custom") {
      const ve = validateSafeMathExpression(expr);
      if (!ve.valid) {
        setError({ errorType: "InputValidationError", message: ve.error! });
        return;
      }
    }
    const vn = validateIntegerRange(
      n,
      "Subintervals n",
      STUDIO_LIMITS.QUAD_SUBINTERVALS_MIN,
      STUDIO_LIMITS.QUAD_SUBINTERVALS_MAX,
    );
    if (!vn.valid) {
      setError({ errorType: "ResourceLimitError", message: vn.error! });
      return;
    }
    for (const [val, lbl] of [[a, "Lower bound a"], [b, "Upper bound b"]] as const) {
      const vf = validateFiniteNumber(val, lbl);
      if (!vf.valid) {
        setError({ errorType: "InputValidationError", message: vf.error! });
        return;
      }
    }
    setRunning(true);
    const res = await workerManager.run<IntegrationLabResult>("integration", {
      presetId,
      expression: expr,
      a,
      b,
      n,
    });
    setRunning(false);
    if (!res.ok) {
      setError(res.error ?? { errorType: "ExecutionError", message: "Quadrature execution failed." });
      return;
    }
    setResult(res.data ?? null);
  };

  const exportCsv = () => {
    if (!result) return;
    downloadCsv(
      "numerion_integration_refinement.csv",
      ["n", "h", "trapezoidal_abs_error", "simpson_abs_error"],
      result.refinement.map((r) => [r.n, r.h, r.trap_err, r.simp_err]),
    );
  };

  return (
    <div className="lab-workspace" data-testid="lab-integration">
      <div className="panel controls-stack">
        <div>
          <div className="eyebrow">Laboratory 02</div>
          <h2>Numerical Integration</h2>
          <MathFormula tex="T_n \sim \mathcal{O}(h^2), \quad S_n \sim \mathcal{O}(h^4)" display />
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="quad-preset">Integrand Catalogue</label>
          <select id="quad-preset" value={presetId} onChange={(e) => selectPreset(e.target.value)}>
            {PRESETS.map((p) => (
              <option key={p.id} value={p.id}>{p.label}</option>
            ))}
          </select>
        </div>

        {presetId === "custom" ? (
          <div className="field-group">
            <label className="field-label" htmlFor="quad-expr">Safe Expression f(x)</label>
            <input id="quad-expr" type="text" value={expr} onChange={(e) => setExpr(e.target.value)} />
          </div>
        ) : null}

        <div className="field-row">
          <div className="field-group">
            <label className="field-label" htmlFor="quad-a">Lower Bound a</label>
            <input id="quad-a" type="number" step="0.1" value={a} onChange={(e) => setA(Number(e.target.value))} />
          </div>
          <div className="field-group">
            <label className="field-label" htmlFor="quad-b">Upper Bound b</label>
            <input id="quad-b" type="number" step="0.1" value={b} onChange={(e) => setB(Number(e.target.value))} />
          </div>
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="quad-n">Subintervals n (even required for Simpson, ≤4000)</label>
          <input
            id="quad-n"
            type="number"
            min={2}
            max={STUDIO_LIMITS.QUAD_SUBINTERVALS_MAX}
            value={n}
            onChange={(e) => setN(Number(e.target.value))}
          />
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn-primary"
            onClick={runComputation}
            disabled={running}
            data-testid="btn-run-integration"
          >
            {running ? "Integrating..." : "Compute Quadrature"}
          </button>
          <button type="button" className="btn-secondary" onClick={() => selectPreset("sin_x")}>Reset</button>
        </div>

        {result ? (
          <div className="btn-row">
            <button type="button" className="btn-secondary" onClick={exportCsv}>Export CSV</button>
            <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_integration.json", result)}>
              Export JSON
            </button>
          </div>
        ) : null}
      </div>

      <div className="controls-stack">
        <DiagnosticBanner error={error} context="numerion.integration" />
        {!result ? (
          <div className="panel">
            <h3>Ready to compute with <code className="mono">numerion.integration</code></h3>
            <p style={{ color: "var(--text-secondary)" }}>
              Try entering an odd value of <code className="mono">n</code> to inspect how{" "}
              <code className="mono">simpson</code> raises <code className="mono">NumerionValidationError</code>{" "}
              while <code className="mono">trapezoidal</code> completes normally.
            </p>
          </div>
        ) : (
          <>
            <div className="panel">
              <div className="panel-header">
                <h3>Quadrature Estimates &amp; Analytical Reference</h3>
                {result.exactValue !== null ? (
                  <span className="tag">Analytical Ref: {result.exactValue.toPrecision(12)}</span>
                ) : (
                  <span className="tag warn">No closed-form reference (custom)</span>
                )}
              </div>
              <div className="table-wrap">
                <table className="sci-table" data-testid="integration-results-table">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>Status</th>
                      <th>Integral Value</th>
                      <th>Abs Error</th>
                      <th>Rel Error</th>
                      <th>Evals</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.methods.map((m) => (
                      <tr key={m.method}>
                        <td className="mono">{m.method}</td>
                        <td>
                          {m.ok ? (
                            <span className="tag ok">OK</span>
                          ) : (
                            <span className="tag err">{m.error?.errorType}</span>
                          )}
                        </td>
                        <td className="num">{m.ok && m.value !== null ? m.value.toPrecision(12) : m.error?.message}</td>
                        <td className="num">{m.abs_error !== null ? m.abs_error.toExponential(3) : "—"}</td>
                        <td className="num">{m.rel_error !== null ? m.rel_error.toExponential(3) : "—"}</td>
                        <td className="num">{m.evaluations}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {result.trapOrder.length > 0 ? (
                <div className="callout">
                  Empirical convergence orders via <code className="mono">estimate_convergence_order</code>:{" "}
                  <strong>Trapezoidal</strong> ≈ <code className="mono">{result.trapOrder[result.trapOrder.length - 1]?.toFixed(3)}</code>
                  {result.simpOrder.length > 0 ? (
                    <>
                      {" · "}<strong>Simpson</strong> ≈ <code className="mono">{result.simpOrder[result.simpOrder.length - 1]?.toFixed(3)}</code>
                    </>
                  ) : null}
                </div>
              ) : null}
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3>Geometric Subdivision Visualization</h3>
              </div>
              <SciPlot
                theme={theme}
                data={[
                  {
                    x: result.xFine,
                    y: result.yFine,
                    type: "scatter",
                    mode: "lines",
                    name: `f(x) = ${result.expression} (reference curve)`,
                    line: { width: 2 },
                  },
                  {
                    x: result.xNodes,
                    y: result.yNodes,
                    type: "scatter",
                    mode: "lines+markers",
                    fill: "tozeroy",
                    fillcolor: "rgba(199,131,85,0.18)",
                    name: "Trapezoidal panels (visual sample)",
                    line: { dash: "dot", width: 1.5 },
                  },
                ]}
                layout={{ xaxis: { title: "x" }, yaxis: { title: "f(x)" } }}
                height={290}
                ariaLabel="Composite quadrature geometric visualization"
              />
            </div>

            {result.refinement.length > 0 ? (
              <div className="panel">
                <div className="panel-header">
                  <h3>Refinement Error Comparison (log–log)</h3>
                </div>
                <SciPlot
                  theme={theme}
                  data={[
                    {
                      x: result.refinement.map((r) => r.h),
                      y: result.refinement.map((r) => Math.max(r.trap_err ?? 1e-16, 1e-16)),
                      type: "scatter",
                      mode: "lines+markers",
                      name: "NUMERION trapezoidal |error|",
                    },
                    {
                      x: result.refinement.map((r) => r.h),
                      y: result.refinement.map((r) => Math.max(r.simp_err ?? 1e-16, 1e-16)),
                      type: "scatter",
                      mode: "lines+markers",
                      name: "NUMERION simpson |error|",
                    },
                  ]}
                  layout={{
                    xaxis: { title: "Step size h", type: "log" },
                    yaxis: { title: "Absolute error", type: "log" },
                  }}
                  height={280}
                  ariaLabel="Quadrature refinement log-log error plot"
                />
              </div>
            ) : null}
          </>
        )}
      </div>
    </div>
  );
}
