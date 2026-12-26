import { useState } from "react";
import { DiagnosticBanner } from "../components/DiagnosticBanner";
import { MathFormula } from "../components/MathFormula";
import { SciPlot } from "../components/SciPlot";
import { downloadJson } from "../engine/export";
import type { NumerionDiagnosticError, StabilityLabResult, ThemeMode } from "../engine/types";
import { workerManager } from "../engine/workerManager";

export function Lab06Stability({ theme }: { theme: ThemeMode }) {
  const [lambdaReal, setLambdaReal] = useState(-2.0);
  const [lambdaImag, setLambdaImag] = useState(0.0);
  const [h, setH] = useState(1.1);
  const [nSteps, setNSteps] = useState(20);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<NumerionDiagnosticError | null>(null);
  const [result, setResult] = useState<StabilityLabResult | null>(null);

  const runComputation = async () => {
    setError(null);
    setRunning(true);
    const res = await workerManager.run<StabilityLabResult>("stability", {
      lambdaReal,
      lambdaImag,
      h,
      nSteps,
    });
    setRunning(false);
    if (!res.ok) {
      setError(res.error ?? { errorType: "ExecutionError", message: "Stability experiment failed." });
      return;
    }
    setResult(res.data ?? null);
  };

  return (
    <div className="lab-workspace" data-testid="lab-stability">
      <div className="panel controls-stack">
        <div>
          <div className="eyebrow">Laboratory 06</div>
          <h2>Numerical Stability</h2>
          <MathFormula tex="y' = \lambda y, \quad z = h\lambda, \quad |R(z)| \le 1" display />
        </div>

        <div className="callout" style={{ fontSize: "0.82rem" }}>
          <MathFormula tex="R_1(z) = 1 + z" display />
          <MathFormula tex="R_2(z) = 1 + z + \frac{z^2}{2}" display />
          <MathFormula tex="R_4(z) = 1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}" display />
        </div>

        <div className="field-row">
          <div className="field-group">
            <label className="field-label" htmlFor="stab-lr">Re(λ)</label>
            <input id="stab-lr" type="number" step="0.5" value={lambdaReal} onChange={(e) => setLambdaReal(Number(e.target.value))} />
          </div>
          <div className="field-group">
            <label className="field-label" htmlFor="stab-li">Im(λ)</label>
            <input id="stab-li" type="number" step="0.5" value={lambdaImag} onChange={(e) => setLambdaImag(Number(e.target.value))} />
          </div>
        </div>

        <div className="field-row">
          <div className="field-group">
            <label className="field-label" htmlFor="stab-h">Step Size h</label>
            <input id="stab-h" type="number" step="0.1" min={0.01} max={5} value={h} onChange={(e) => setH(Number(e.target.value))} />
          </div>
          <div className="field-group">
            <label className="field-label" htmlFor="stab-n">Steps (≤500)</label>
            <input id="stab-n" type="number" min={5} max={500} value={nSteps} onChange={(e) => setNSteps(Number(e.target.value))} />
          </div>
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn-primary"
            onClick={runComputation}
            disabled={running}
            data-testid="btn-run-stability"
          >
            {running ? "Analyzing..." : "Run Stability Experiment"}
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => {
              setLambdaReal(-2.0);
              setLambdaImag(0.0);
              setH(1.1);
              setNSteps(20);
            }}
          >
            Reset
          </button>
        </div>

        {result ? (
          <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_stability.json", result)}>
            Export JSON
          </button>
        ) : null}
      </div>

      <div className="controls-stack">
        <DiagnosticBanner error={error} context="numerion.ode (stability)" />
        {!result ? (
          <div className="panel">
            <h3>Accuracy vs. Absolute Stability</h3>
            <p style={{ color: "var(--text-secondary)" }}>
              With <MathFormula tex="\lambda = -2, h = 1.1" />, we obtain <MathFormula tex="z = -2.2" />: Euler and RK2
              exceed their exact real stability boundary (<MathFormula tex="z^* = -2" />) and diverge, while RK4
              (<MathFormula tex="z^* \approx -2.7853" />) remains stable. Click <strong>Run Stability Experiment</strong>{" "}
              to test live with NUMERION.
            </p>
          </div>
        ) : (
          <>
            <div className="panel">
              <div className="panel-header">
                <h3>Amplification Factors at z = {result.zReal.toFixed(3)} + {result.zImag.toFixed(3)}i</h3>
              </div>
              <div className="metric-grid" data-testid="stability-metrics">
                {(["euler", "rk2", "rk4"] as const).map((m) => {
                  const amp = result.amplificationFactors[m];
                  const stable = amp <= 1.0 + 1e-12;
                  return (
                    <div className="metric-card" key={m}>
                      <div className="metric-label">{m.toUpperCase()} |R(z)|</div>
                      <div className="metric-value">
                        {amp.toFixed(5)}{" "}
                        <span className={`tag ${stable ? "ok" : "err"}`}>{stable ? "STABLE" : "UNSTABLE"}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="callout">
                <strong>Sampled Contours vs. Exact Boundaries:</strong> The complex-plane contours below are sampled on a
                91×91 grid (<MathFormula tex="|R(z)| = 1" />) for visual illustration; exact real-axis stability intervals
                are <MathFormula tex="[-2, 0]" /> (Euler), <MathFormula tex="[-2, 0]" /> (RK2), and{" "}
                <MathFormula tex="[-2.78529356\dots, 0]" /> (RK4).
              </div>
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3>Sampled Complex-Plane Stability Regions (|R(z)| = 1)</h3>
              </div>
              <SciPlot
                theme={theme}
                data={[
                  {
                    x: result.gridReal,
                    y: result.gridImag,
                    z: result.magEuler,
                    type: "contour",
                    name: "Euler |R1(z)|=1 (sampled)",
                    contours: { start: 1, end: 1, size: 1, coloring: "lines" },
                    line: { width: 2, color: "#D97365" },
                    showscale: false,
                  },
                  {
                    x: result.gridReal,
                    y: result.gridImag,
                    z: result.magRk2,
                    type: "contour",
                    name: "RK2 |R2(z)|=1 (sampled)",
                    contours: { start: 1, end: 1, size: 1, coloring: "lines" },
                    line: { width: 2, color: "#E9B89C" },
                    showscale: false,
                  },
                  {
                    x: result.gridReal,
                    y: result.gridImag,
                    z: result.magRk4,
                    type: "contour",
                    name: "RK4 |R4(z)|=1 (sampled)",
                    contours: { start: 1, end: 1, size: 1, coloring: "lines" },
                    line: { width: 2.5, color: "#C78355" },
                    showscale: false,
                  },
                  {
                    x: [result.zReal],
                    y: [result.zImag],
                    type: "scatter",
                    mode: "markers",
                    name: "Current z = hλ",
                    marker: { size: 11, symbol: "x", color: "#90B883" },
                  },
                ]}
                layout={{
                  xaxis: { title: "Re(z) = Re(hλ)" },
                  yaxis: { title: "Im(z) = Im(hλ)", scaleanchor: "x" },
                }}
                height={340}
                ariaLabel="Sampled complex-plane stability contours for Euler, RK2, and RK4"
              />
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3>Live NUMERION Dahlquist Response (Re y(t))</h3>
              </div>
              <SciPlot
                theme={theme}
                data={[
                  { x: result.dahlquist.t, y: result.dahlquist.exact, type: "scatter", mode: "lines", name: "Exact Reference", line: { dash: "dash", width: 1.5 } },
                  { x: result.dahlquist.t, y: result.dahlquist.euler, type: "scatter", mode: "lines+markers", name: "NUMERION Euler" },
                  { x: result.dahlquist.t, y: result.dahlquist.rk2, type: "scatter", mode: "lines+markers", name: "NUMERION RK2" },
                  { x: result.dahlquist.t, y: result.dahlquist.rk4, type: "scatter", mode: "lines+markers", name: "NUMERION RK4" },
                ]}
                layout={{ xaxis: { title: "t" }, yaxis: { title: "Re(y(t))" } }}
                height={290}
                ariaLabel="Live NUMERION Dahlquist stability response"
              />
            </div>
          </>
        )}
      </div>
    </div>
  );
}
