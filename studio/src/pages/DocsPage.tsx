import { useState } from "react";
import { DiagnosticBanner } from "../components/DiagnosticBanner";
import type { EntryPointParityReport, NumerionDiagnosticError } from "../engine/types";
import { workerManager } from "../engine/workerManager";

const ENTRY_POINTS = [
  { name: "bisect", module: "numerion.roots", contract: "Sign-changing bracket [a, b]; overflow-safe midpoint; returns BisectionResult." },
  { name: "newton", module: "numerion.roots", contract: "Derivative-assisted local root finder; returns structured RootResult with TerminationReason.ZERO_DERIVATIVE on zero derivative." },
  { name: "secant", module: "numerion.roots", contract: "Derivative-free two-point secant iteration; superlinear convergence near simple roots." },
  { name: "trapezoidal", module: "numerion.integration", contract: "Composite O(h²) quadrature using math.fsum; n >= 1." },
  { name: "simpson", module: "numerion.integration", contract: "Composite O(h⁴) quadrature using math.fsum; requires even n >= 2." },
  { name: "lu_factor", module: "numerion.linalg", contract: "Partial-pivoting PA = LU; returns frozen LUFactorization with pivots, L, U, near_singular." },
  { name: "forward_substitute", module: "numerion.linalg", contract: "Solves L y = b for lower-triangular L." },
  { name: "backward_substitute", module: "numerion.linalg", contract: "Solves U x = y for upper-triangular U." },
  { name: "lu_solve", module: "numerion.linalg", contract: "Reuses existing LUFactorization in O(n²) per right-hand side." },
  { name: "gaussian_solve", module: "numerion.linalg", contract: "Single-call pivoted linear system solver returning LinearSolveResult." },
  { name: "BarycentricInterpolator", module: "numerion.interpolation", contract: "Second-form barycentric interpolator; rejects extrapolation via NumerionValidationError." },
  { name: "euler", module: "numerion.ode", contract: "Explicit fixed-step forward Euler (1 eval/step); returns failure prefix on non-finite states." },
  { name: "rk2", module: "numerion.ode", contract: "Explicit fixed-step midpoint RK2 (2 evals/step); scalar and vector IVPs." },
  { name: "rk4", module: "numerion.ode", contract: "Explicit fixed-step classical RK4 (4 evals/step); scalar and vector IVPs." },
  { name: "absolute_error", module: "numerion.analysis", contract: "Computes |approx − exact| with strict finite-input validation." },
  { name: "relative_error", module: "numerion.analysis", contract: "Computes |approx − exact| / |exact|; returns 0.0 for (0.0, 0.0) and raises ZeroDivisionError for (nonzero, 0.0)." },
  { name: "estimate_convergence_order", module: "numerion.analysis", contract: "Computes log(e_k / e_{k+1}) / log(h_k / h_{k+1}) from step/error sequences." },
  { name: "residual", module: "numerion.analysis", contract: "Computes r = b − A x in IEEE 754 binary64." },
  { name: "normalized_backward_error", module: "numerion.analysis", contract: "Computes ||b − A x||∞ / (||A||∞ ||x||∞ + ||b||∞)." },
];

export function DocsPage() {
  const [running, setRunning] = useState(false);
  const [report, setReport] = useState<EntryPointParityReport | null>(null);
  const [error, setError] = useState<NumerionDiagnosticError | null>(null);

  const run19Check = async () => {
    setError(null);
    setRunning(true);
    const res = await workerManager.run<EntryPointParityReport>("verify_19", {});
    setRunning(false);
    if (!res.ok) {
      setError(res.error ?? { errorType: "ExecutionError", message: "19-entry-point check failed." });
    } else {
      setReport(res.data ?? null);
    }
  };

  return (
    <div className="controls-stack" data-testid="page-docs">
      <div className="panel">
        <div className="eyebrow">Documentation &amp; API Inventory</div>
        <h1>NUMERION Public Method Inventory (19 Entry Points)</h1>
        <p style={{ color: "var(--text-secondary)", maxWidth: "80ch" }}>
          NUMERION requires Python <code className="mono">&gt;=3.12</code> and{" "}
          <code className="mono">numpy&gt;=2.1,&lt;3.0</code> as its sole mandatory runtime dependency.
          The browser Studio loads the verified wheel directly inside a dedicated Pyodide 0.29.5 Web Worker.
        </p>

        <div className="btn-row" style={{ marginTop: "0.75rem" }}>
          <button
            type="button"
            className="btn-primary"
            onClick={run19Check}
            disabled={running}
            data-testid="btn-verify-19"
          >
            {running ? "Executing 19 Entry Points in Browser..." : "Run Live 19-Entry-Point Browser Verification"}
          </button>
        </div>

        <DiagnosticBanner error={error} context="19-Entry-Point Verification" />

        {report ? (
          <div className="callout" data-testid="verify-19-output" style={{ marginTop: "0.8rem" }}>
            <strong>Live Browser Verification Passed:</strong>{" "}
            <span className="tag ok">{report.entryPointsVerified}/19 entry points executed</span>
            <pre className="mono" style={{ fontSize: "0.78rem", overflowX: "auto", marginTop: "0.5rem" }}>
              {JSON.stringify(report.results, null, 2)}
            </pre>
          </div>
        ) : null}
      </div>

      <div className="panel">
        <div className="table-wrap">
          <table className="sci-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Entry Point</th>
                <th>Module</th>
                <th>Numerical Contract</th>
              </tr>
            </thead>
            <tbody>
              {ENTRY_POINTS.map((ep, i) => (
                <tr key={ep.name}>
                  <td className="mono">{String(i + 1).padStart(2, "0")}</td>
                  <td className="mono" style={{ fontWeight: 600 }}>{ep.name}</td>
                  <td className="mono" style={{ fontSize: "0.8rem" }}>{ep.module}</td>
                  <td>{ep.contract}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <h2>Python Installation &amp; Static Hosting Notes</h2>
        <pre className="mono" style={{ background: "var(--bg-canvas)", padding: "0.85rem", borderRadius: "5px", overflowX: "auto", fontSize: "0.82rem" }}>
{`# Install frozen Python library from repository root
pip install -e .

# Optional extras (development, verification, educational notebooks)
pip install -e ".[dev,verify,edu]"

# Run NUMERION Studio locally
cd studio
npm install
npm run dev`}
        </pre>
        <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem" }}>
          <strong>Offline Hosting Note:</strong> By default, NUMERION Studio loads the Pyodide 0.29.5 WebAssembly runtime
          and NumPy 2.2.5 wheel from the official Pyodide CDN while serving{" "}
          <code className="mono">numerion-0.5.0.dev0-py3-none-any.whl</code> from its own static origin. Full offline
          execution requires self-hosting the Pyodide distribution locally and setting{" "}
          <code className="mono">VITE_PYODIDE_INDEX_URL</code>.
        </p>
      </div>
    </div>
  );
}
