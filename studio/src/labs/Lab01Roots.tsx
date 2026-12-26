import { useState } from "react";
import { DiagnosticBanner } from "../components/DiagnosticBanner";
import { MathFormula } from "../components/MathFormula";
import { SciPlot } from "../components/SciPlot";
import { downloadCsv, downloadJson } from "../engine/export";
import { STUDIO_LIMITS } from "../engine/limits";
import type { NumerionDiagnosticError, RootLabResult, ThemeMode } from "../engine/types";
import {
  validateFiniteNumber,
  validateIntegerRange,
  validateSafeMathExpression,
} from "../engine/validation";
import { workerManager } from "../engine/workerManager";

const PRESETS = [
  { id: "sqrt2", label: "x² − 2 = 0 (√2)", a: 1, b: 2, x0: 1.5, x1: 2.0, tex: "f(x) = x^2 - 2" },
  { id: "cos_minus_x", label: "cos(x) − x = 0 (Dottie)", a: 0, b: 1, x0: 0.5, x1: 1.0, tex: "f(x) = \\cos(x) - x" },
  { id: "cubic_wilkinson", label: "x³ − x − 2 = 0", a: 1, b: 2, x0: 1.5, x1: 2.0, tex: "f(x) = x^3 - x - 2" },
  { id: "exp_decay_cross", label: "exp(−x) − 0.25 = 0", a: 0, b: 3, x0: 1.0, x1: 2.0, tex: "f(x) = e^{-x} - 0.25" },
  { id: "custom", label: "Custom Safe Expression", a: 1, b: 2, x0: 1.5, x1: 2.0, tex: "f(x)" },
];

export function Lab01Roots({ theme }: { theme: ThemeMode }) {
  const [presetId, setPresetId] = useState("sqrt2");
  const [expr, setExpr] = useState("x**2 - 2");
  const [derivExpr, setDerivExpr] = useState("2*x");
  const [a, setA] = useState(1);
  const [b, setB] = useState(2);
  const [x0, setX0] = useState(1.5);
  const [x1, setX1] = useState(2.0);
  const [tolExp, setTolExp] = useState(-10);
  const [maxIter, setMaxIter] = useState(60);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<NumerionDiagnosticError | null>(null);
  const [result, setResult] = useState<RootLabResult | null>(null);

  const selectPreset = (id: string) => {
    setPresetId(id);
    const p = PRESETS.find((item) => item.id === id);
    if (p) {
      setA(p.a);
      setB(p.b);
      setX0(p.x0);
      setX1(p.x1);
    }
  };

  const resetDefaults = () => {
    selectPreset("sqrt2");
    setExpr("x**2 - 2");
    setDerivExpr("2*x");
    setTolExp(-10);
    setMaxIter(60);
    setError(null);
  };

  const runComputation = async () => {
    setError(null);
    if (presetId === "custom") {
      const v1 = validateSafeMathExpression(expr);
      if (!v1.valid) {
        setError({ errorType: "InputValidationError", message: v1.error! });
        return;
      }
      if (derivExpr.trim()) {
        const v2 = validateSafeMathExpression(derivExpr);
        if (!v2.valid) {
          setError({ errorType: "InputValidationError", message: `Derivative: ${v2.error!}` });
          return;
        }
      }
    }
    const vIter = validateIntegerRange(
      maxIter,
      "Max iterations",
      STUDIO_LIMITS.ROOT_MAX_ITER_MIN,
      STUDIO_LIMITS.ROOT_MAX_ITER_MAX,
    );
    if (!vIter.valid) {
      setError({ errorType: "ResourceLimitError", message: vIter.error! });
      return;
    }
    for (const [val, lbl] of [
      [a, "Bracket a"],
      [b, "Bracket b"],
      [x0, "Initial x0"],
      [x1, "Secant x1"],
    ] as const) {
      const vf = validateFiniteNumber(val, lbl);
      if (!vf.valid) {
        setError({ errorType: "InputValidationError", message: vf.error! });
        return;
      }
    }

    setRunning(true);
    const tol = Math.pow(10, tolExp);
    const res = await workerManager.run<RootLabResult>("roots", {
      presetId,
      expression: expr,
      derivativeExpression: derivExpr,
      a,
      b,
      x0,
      x1,
      atol: tol,
      rtol: tol,
      maxIter,
    });
    setRunning(false);
    if (!res.ok) {
      setError(res.error ?? { errorType: "ExecutionError", message: "Unknown root-finding error." });
      return;
    }
    setResult(res.data ?? null);
  };

  const exportCsv = () => {
    if (!result) return;
    const rows: Array<Array<string | number | null>> = [];
    for (const m of result.methods) {
      for (const row of m.trace) {
        rows.push([m.method, row.iteration, row.x, row.fx, row.step_or_enclosure, row.diagnostic_kind]);
      }
    }
    downloadCsv(
      "numerion_roots_trace.csv",
      ["method", "iteration", "x", "f(x)", "step_or_enclosure", "diagnostic_kind"],
      rows,
    );
  };

  const activePreset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[0];

  const fnTraces: Record<string, unknown>[] = result
    ? [
        {
          x: result.xGrid,
          y: result.yGrid,
          type: "scatter",
          mode: "lines",
          name: `f(x) = ${result.expression} (sampled)`,
          line: { width: 2 },
        },
        ...result.methods
          .filter((m) => m.ok && m.root !== null)
          .map((m) => ({
            x: [m.root],
            y: [0],
            type: "scatter",
            mode: "markers",
            name: `NUMERION ${m.method} root`,
            marker: { size: 10 },
          })),
      ]
    : [];

  const convTraces: Record<string, unknown>[] = result
    ? result.methods
        .filter((m) => m.ok && m.trace.length > 0)
        .map((m) => ({
          x: m.trace.map((r) => r.iteration),
          y: m.trace.map((r) => Math.max(Math.abs(r.fx ?? 0), 1e-16)),
          type: "scatter",
          mode: "lines+markers",
          name: `NUMERION ${m.method} |f(x_k)|`,
        }))
    : [];

  return (
    <div className="lab-workspace" data-testid="lab-roots">
      <div className="panel controls-stack">
        <div>
          <div className="eyebrow">Laboratory 01</div>
          <h2>Root Finding</h2>
          <MathFormula tex="f(x^*) = 0 \quad (\text{bisect, newton, secant})" display />
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="root-preset">Function Catalogue</label>
          <select id="root-preset" value={presetId} onChange={(e) => selectPreset(e.target.value)}>
            {PRESETS.map((p) => (
              <option key={p.id} value={p.id}>{p.label}</option>
            ))}
          </select>
        </div>

        {presetId === "custom" ? (
          <>
            <div className="field-group">
              <label className="field-label" htmlFor="root-expr">Safe Expression f(x)</label>
              <input id="root-expr" type="text" value={expr} onChange={(e) => setExpr(e.target.value)} />
            </div>
            <div className="field-group">
              <label className="field-label" htmlFor="root-dexpr">Derivative f&apos;(x) (optional)</label>
              <input id="root-dexpr" type="text" value={derivExpr} onChange={(e) => setDerivExpr(e.target.value)} />
            </div>
          </>
        ) : (
          <div className="callout">
            <MathFormula tex={activePreset.tex} />
          </div>
        )}

        <div className="field-row">
          <div className="field-group">
            <label className="field-label" htmlFor="root-a">Bisect Bracket a</label>
            <input id="root-a" type="number" step="0.1" value={a} onChange={(e) => setA(Number(e.target.value))} />
          </div>
          <div className="field-group">
            <label className="field-label" htmlFor="root-b">Bisect Bracket b</label>
            <input id="root-b" type="number" step="0.1" value={b} onChange={(e) => setB(Number(e.target.value))} />
          </div>
        </div>

        <div className="field-row">
          <div className="field-group">
            <label className="field-label" htmlFor="root-x0">Newton / Secant x₀</label>
            <input id="root-x0" type="number" step="0.1" value={x0} onChange={(e) => setX0(Number(e.target.value))} />
          </div>
          <div className="field-group">
            <label className="field-label" htmlFor="root-x1">Secant x₁</label>
            <input id="root-x1" type="number" step="0.1" value={x1} onChange={(e) => setX1(Number(e.target.value))} />
          </div>
        </div>

        <div className="field-row">
          <div className="field-group">
            <label className="field-label" htmlFor="root-tol">Tolerance (10^k)</label>
            <input
              id="root-tol"
              type="number"
              min={-14}
              max={-2}
              value={tolExp}
              onChange={(e) => setTolExp(Number(e.target.value))}
            />
          </div>
          <div className="field-group">
            <label className="field-label" htmlFor="root-maxiter">Max Iter (≤500)</label>
            <input
              id="root-maxiter"
              type="number"
              min={1}
              max={STUDIO_LIMITS.ROOT_MAX_ITER_MAX}
              value={maxIter}
              onChange={(e) => setMaxIter(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn-primary"
            onClick={runComputation}
            disabled={running}
            data-testid="btn-run-roots"
          >
            {running ? "Running NUMERION..." : "Run Root Solvers"}
          </button>
          <button type="button" className="btn-secondary" onClick={resetDefaults}>
            Reset
          </button>
        </div>

        {result ? (
          <div className="btn-row">
            <button type="button" className="btn-secondary" onClick={exportCsv}>Export Trace CSV</button>
            <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_roots.json", result)}>
              Export JSON
            </button>
          </div>
        ) : null}
      </div>

      <div className="controls-stack">
        <DiagnosticBanner error={error} context="numerion.roots" />

        {!result ? (
          <div className="panel">
            <h3>Ready to compute with frozen <code className="mono">numerion.roots</code></h3>
            <p style={{ color: "var(--text-secondary)" }}>
              Click <strong>Run Root Solvers</strong> to execute <code className="mono">bisect</code>,{" "}
              <code className="mono">newton</code>, and <code className="mono">secant</code> inside the Pyodide Web Worker
              and inspect their actual iteration traces, termination reasons, and evaluation counts.
            </p>
          </div>
        ) : (
          <>
            <div className="panel">
              <div className="panel-header">
                <h3>Method Comparison &amp; Termination Diagnostics</h3>
                <span className="tag">Source: numerion.roots</span>
              </div>
              <div className="table-wrap">
                <table className="sci-table" data-testid="roots-results-table">
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>Status</th>
                      <th>Root</th>
                      <th>|f(root)|</th>
                      <th>Step / Enclosure Diagnostic</th>
                      <th>Iters</th>
                      <th>Library f / f&apos; Evals</th>
                      <th>Termination Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.methods.map((m) => (
                      <tr key={m.method}>
                        <td className="mono">{m.method}</td>
                        <td>
                          {m.ok ? (
                            <span className={`tag ${m.converged ? "ok" : "warn"}`}>
                              {m.converged ? "CONVERGED" : "NOT CONVERGED"}
                            </span>
                          ) : (
                            <span className="tag err">{m.error?.errorType ?? "ERROR"}</span>
                          )}
                        </td>
                        <td className="num">{m.root !== null ? m.root.toPrecision(12) : "—"}</td>
                        <td className="num">{m.residual !== null ? Math.abs(m.residual).toExponential(2) : "—"}</td>
                        <td className="mono" style={{ fontSize: "0.76rem" }}>
                          {m.method === "bisect" && m.ok ? (
                            <div>
                              <div>
                                bracket:{" "}
                                {m.bracket ? `[${m.bracket[0].toPrecision(6)}, ${m.bracket[1].toPrecision(6)}]` : "—"}
                              </div>
                              <div>
                                half-width: {m.bracket_half_width !== null ? m.bracket_half_width.toExponential(2) : "—"} ·{" "}
                                enclosure: {m.candidate_enclosure !== null ? m.candidate_enclosure.toExponential(2) : "—"}
                              </div>
                            </div>
                          ) : m.ok ? (
                            <span>last |Δx|: {m.last_step !== null ? m.last_step.toExponential(2) : "—"}</span>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td className="num">{m.iterations}</td>
                        <td className="num">
                          {m.function_evaluations} / {m.derivative_evaluations}
                          {m.derivative_approximated ? (
                            <div style={{ fontSize: "0.72rem", color: "var(--accent-copper)" }}>
                              (+{m.derivative_approx_f_evals} FD f-evals)
                            </div>
                          ) : null}
                        </td>
                        <td className="mono" style={{ fontSize: "0.78rem" }}>
                          {m.ok ? m.termination_reason : m.error?.message}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {result.methods.some((m) => m.derivative_approximated) ? (
                <div className="callout warn" style={{ marginTop: "0.75rem" }} data-testid="newton-fd-notice">
                  <strong>Finite-Difference Derivative Notice:</strong> No analytical derivative{" "}
                  <code className="mono">f&apos;(x)</code> was provided for the custom expression. Newton used a central
                  finite-difference wrapper; its extra <code className="mono">f(x)</code> evaluations are reported
                  separately from <code className="mono">numerion.roots.newton</code>&apos;s library-reported{" "}
                  <code className="mono">function_evaluations</code>.
                </div>
              ) : null}
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3>Function Curve &amp; Computed Roots</h3>
              </div>
              <SciPlot
                theme={theme}
                data={fnTraces}
                layout={{ xaxis: { title: "x" }, yaxis: { title: "f(x)" } }}
                height={300}
                ariaLabel="Root finding function curve and computed roots"
              />
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3>Residual Convergence Trace |f(xₖ)|</h3>
              </div>
              <SciPlot
                theme={theme}
                data={convTraces}
                layout={{
                  xaxis: { title: "Iteration k" },
                  yaxis: { title: "|f(x_k)|", type: "log" },
                }}
                height={290}
                ariaLabel="Root finding convergence plot"
              />
            </div>
          </>
        )}
      </div>
    </div>
  );
}
