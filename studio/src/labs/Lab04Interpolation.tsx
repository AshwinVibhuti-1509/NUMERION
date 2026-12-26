import { useState } from "react";
import { DiagnosticBanner } from "../components/DiagnosticBanner";
import { MathFormula } from "../components/MathFormula";
import { SciPlot } from "../components/SciPlot";
import { downloadJson } from "../engine/export";
import { STUDIO_LIMITS } from "../engine/limits";
import type { InterpolationLabResult, NumerionDiagnosticError, ThemeMode } from "../engine/types";
import { validateIntegerRange } from "../engine/validation";
import { workerManager } from "../engine/workerManager";

export function Lab04Interpolation({ theme }: { theme: ThemeMode }) {
  const [presetId, setPresetId] = useState("runge");
  const [nNodes, setNNodes] = useState(11);
  const [customX, setCustomX] = useState("-1, -0.5, 0, 0.5, 1");
  const [customY, setCustomY] = useState("0.0385, 0.1379, 1.0, 0.1379, 0.0385");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<NumerionDiagnosticError | null>(null);
  const [result, setResult] = useState<InterpolationLabResult | null>(null);

  const runComputation = async () => {
    setError(null);
    let payload: Record<string, unknown> = { presetId, nNodes };
    if (presetId === "custom") {
      const xs = customX.split(",").map((s) => Number(s.trim()));
      const ys = customY.split(",").map((s) => Number(s.trim()));
      if (xs.some((v) => !Number.isFinite(v)) || ys.some((v) => !Number.isFinite(v)) || xs.length !== ys.length) {
        setError({ errorType: "InputValidationError", message: "Custom nodes X and values Y must be equal-length lists of finite numbers." });
        return;
      }
      payload = { presetId: "custom", nodesX: xs, nodesY: ys, nNodes: xs.length };
    } else {
      const vn = validateIntegerRange(nNodes, "Node count", STUDIO_LIMITS.INTERP_NODES_MIN, STUDIO_LIMITS.INTERP_NODES_MAX);
      if (!vn.valid) {
        setError({ errorType: "ResourceLimitError", message: vn.error! });
        return;
      }
    }

    setRunning(true);
    const res = await workerManager.run<InterpolationLabResult>("interpolation", payload);
    setRunning(false);
    if (!res.ok) {
      setError(res.error ?? { errorType: "ExecutionError", message: "Interpolation failed." });
      return;
    }
    setResult(res.data ?? null);
  };

  return (
    <div className="lab-workspace" data-testid="lab-interpolation">
      <div className="panel controls-stack">
        <div>
          <div className="eyebrow">Laboratory 04</div>
          <h2>Interpolation</h2>
          <MathFormula tex="p(x) = \frac{\sum_j \frac{w_j}{x - x_j} y_j}{\sum_j \frac{w_j}{x - x_j}}" display />
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="int-preset">Function / Node Set</label>
          <select id="int-preset" value={presetId} onChange={(e) => setPresetId(e.target.value)}>
            <option value="runge">Runge Function 1 / (1 + 25x²) on [−1, 1]</option>
            <option value="smooth_sin">Smooth sin(πx) on [−1, 1]</option>
            <option value="abs_v">Non-smooth |x| on [−1, 1]</option>
            <option value="custom">Custom Editable Nodes (x, y)</option>
          </select>
        </div>

        {presetId === "custom" ? (
          <>
            <div className="field-group">
              <label className="field-label" htmlFor="int-cx">Nodes x (comma-separated)</label>
              <input id="int-cx" type="text" value={customX} onChange={(e) => setCustomX(e.target.value)} />
            </div>
            <div className="field-group">
              <label className="field-label" htmlFor="int-cy">Values y (comma-separated)</label>
              <input id="int-cy" type="text" value={customY} onChange={(e) => setCustomY(e.target.value)} />
            </div>
          </>
        ) : (
          <div className="field-group">
            <label className="field-label" htmlFor="int-n">Number of Nodes (2–35)</label>
            <input
              id="int-n"
              type="number"
              min={2}
              max={STUDIO_LIMITS.INTERP_NODES_MAX}
              value={nNodes}
              onChange={(e) => setNNodes(Number(e.target.value))}
            />
          </div>
        )}

        <div className="btn-row">
          <button
            type="button"
            className="btn-primary"
            onClick={runComputation}
            disabled={running}
            data-testid="btn-run-interpolation"
          >
            {running ? "Interpolating..." : "Compute Interpolant"}
          </button>
          <button type="button" className="btn-secondary" onClick={() => { setPresetId("runge"); setNNodes(11); }}>
            Reset
          </button>
        </div>

        {result ? (
          <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_interpolation.json", result)}>
            Export JSON
          </button>
        ) : null}
      </div>

      <div className="controls-stack">
        <DiagnosticBanner error={error} context="numerion.interpolation" />
        {!result ? (
          <div className="panel">
            <h3>Ready to compute with <code className="mono">BarycentricInterpolator</code></h3>
            <p style={{ color: "var(--text-secondary)" }}>
              Compare equidistant nodes (showing Runge edge oscillations at high degree) against Chebyshev-Lobatto
              nodes, and inspect NUMERION&apos;s strict out-of-domain extrapolation restriction.
            </p>
          </div>
        ) : (
          <>
            <div className="panel">
              <div className="panel-header">
                <h3>Approximation Error &amp; Extrapolation Contract</h3>
              </div>
              <div className="metric-grid" data-testid="interp-metrics">
                <div className="metric-card">
                  <div className="metric-label">Equidistant Max |Error|</div>
                  <div className="metric-value">{result.maxError !== null ? result.maxError.toExponential(3) : "N/A (custom)"}</div>
                </div>
                {result.chebyshevComparison ? (
                  <div className="metric-card">
                    <div className="metric-label">Chebyshev-Lobatto Max |Error|</div>
                    <div className="metric-value">{result.chebyshevComparison.maxError?.toExponential(3)}</div>
                  </div>
                ) : null}
                <div className="metric-card">
                  <div className="metric-label">Extrapolation Probe (x = {result.extrapolationTest.queryX.toFixed(2)})</div>
                  <div className="metric-value">
                    <span className={`tag ${result.extrapolationTest.rejected ? "ok" : "err"}`}>
                      {result.extrapolationTest.rejected ? result.extrapolationTest.errorType : "UNEXPECTED"}
                    </span>
                  </div>
                </div>
              </div>
              <div className="callout">
                <strong>Extrapolation Guard Preserved:</strong> Querying <code className="mono">BarycentricInterpolator</code>{" "}
                at <code className="mono">x = {result.extrapolationTest.queryX.toFixed(3)}</code> raised{" "}
                <code className="mono">{result.extrapolationTest.errorType}</code>: {result.extrapolationTest.message}
              </div>
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3>Interpolant Curve vs. Reference</h3>
              </div>
              <SciPlot
                theme={theme}
                data={[
                  ...(result.yRef
                    ? [{ x: result.xEval, y: result.yRef, type: "scatter", mode: "lines", name: "Exact f(x) (reference)", line: { dash: "dash", width: 1.5 } }]
                    : []),
                  { x: result.xEval, y: result.yInterp, type: "scatter", mode: "lines", name: "NUMERION Equidistant Barycentric", line: { width: 2 } },
                  ...(result.chebyshevComparison
                    ? [{ x: result.xEval, y: result.chebyshevComparison.yInterp, type: "scatter", mode: "lines", name: "NUMERION Chebyshev-Lobatto Barycentric", line: { width: 2 } }]
                    : []),
                  { x: result.nodesX, y: result.nodesY, type: "scatter", mode: "markers", name: "Equidistant Sample Nodes", marker: { size: 7 } },
                ]}
                layout={{ xaxis: { title: "x" }, yaxis: { title: "y" } }}
                height={320}
                ariaLabel="Barycentric interpolation comparison curve"
              />
            </div>

            {result.absError ? (
              <div className="panel">
                <div className="panel-header">
                  <h3>Pointwise Approximation Error |p(x) − f(x)|</h3>
                </div>
                <SciPlot
                  theme={theme}
                  data={[
                    {
                      x: result.xEval,
                      y: result.absError.map((v) => Math.max(v, 1e-16)),
                      type: "scatter",
                      mode: "lines",
                      name: "Equidistant |error|",
                    },
                    ...(result.chebyshevComparison?.absError
                      ? [{
                          x: result.xEval,
                          y: result.chebyshevComparison.absError.map((v) => Math.max(v, 1e-16)),
                          type: "scatter",
                          mode: "lines",
                          name: "Chebyshev-Lobatto |error|",
                        }]
                      : []),
                  ]}
                  layout={{ xaxis: { title: "x" }, yaxis: { title: "|p(x) - f(x)|", type: "log" } }}
                  height={270}
                  ariaLabel="Pointwise interpolation error plot"
                />
              </div>
            ) : null}
          </>
        )}
      </div>
    </div>
  );
}
