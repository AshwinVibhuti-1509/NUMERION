import { useState } from "react";
import { DiagnosticBanner } from "../components/DiagnosticBanner";
import { MathFormula } from "../components/MathFormula";
import { SciPlot } from "../components/SciPlot";
import { downloadCsv, downloadJson } from "../engine/export";
import { STUDIO_LIMITS } from "../engine/limits";
import type { NumerionDiagnosticError, ODELabResult, ThemeMode } from "../engine/types";
import { validateFiniteNumber, validateIntegerRange } from "../engine/validation";
import { workerManager } from "../engine/workerManager";

const ODE_PRESETS = [
  { id: "harmonic", label: "2D Harmonic Oscillator (x'' + ω²x = 0)", tEnd: 6.283185, nSteps: 60, paramA: 1.0 },
  { id: "decay", label: "Scalar Exponential Decay (y' = −λy)", tEnd: 4.0, nSteps: 40, paramA: 1.5 },
  { id: "lotka_volterra", label: "2D Lotka-Volterra Predator-Prey", tEnd: 20.0, nSteps: 200, paramA: 1.0 },
  { id: "blowup_failure", label: "Finite-Time Blow-Up (y' = y², Failure Prefix)", tEnd: 1.4, nSteps: 60, paramA: 1.0 },
];

export function Lab05ODE({ theme }: { theme: ThemeMode }) {
  const [presetId, setPresetId] = useState("harmonic");
  const [tEnd, setTEnd] = useState(6.283185);
  const [nSteps, setNSteps] = useState(60);
  const [paramA, setParamA] = useState(1.0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<NumerionDiagnosticError | null>(null);
  const [result, setResult] = useState<ODELabResult | null>(null);

  const selectPreset = (id: string) => {
    setPresetId(id);
    const p = ODE_PRESETS.find((x) => x.id === id);
    if (p) {
      setTEnd(p.tEnd);
      setNSteps(p.nSteps);
      setParamA(p.paramA);
    }
  };

  const runComputation = async () => {
    setError(null);
    const vn = validateIntegerRange(nSteps, "Steps", STUDIO_LIMITS.ODE_STEPS_MIN, STUDIO_LIMITS.ODE_STEPS_MAX);
    if (!vn.valid) {
      setError({ errorType: "ResourceLimitError", message: vn.error! });
      return;
    }
    const vt = validateFiniteNumber(tEnd, "Horizon t_end", 0.01, 500);
    if (!vt.valid) {
      setError({ errorType: "InputValidationError", message: vt.error! });
      return;
    }
    setRunning(true);
    const res = await workerManager.run<ODELabResult>("ode", { presetId, tEnd, nSteps, paramA });
    setRunning(false);
    if (!res.ok) {
      setError(res.error ?? { errorType: "ExecutionError", message: "ODE integration failed." });
      return;
    }
    setResult(res.data ?? null);
  };

  const exportCsv = () => {
    if (!result) return;
    const rk4 = result.solvers.find((s) => s.method === "rk4");
    if (!rk4) return;
    const headers = ["t", ...result.stateLabels];
    const rows = rk4.t.map((tv, i) => [tv, ...rk4.y.map((col) => col[i])]);
    downloadCsv(`numerion_ode_${result.presetId}_rk4.csv`, headers, rows);
  };

  return (
    <div className="lab-workspace" data-testid="lab-ode">
      <div className="panel controls-stack">
        <div>
          <div className="eyebrow">Laboratory 05</div>
          <h2>Differential Equations</h2>
          <MathFormula tex="y'(t) = f(t, y), \quad y(t_0) = y_0" display />
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="ode-preset">Preset IVP System</label>
          <select id="ode-preset" value={presetId} onChange={(e) => selectPreset(e.target.value)}>
            {ODE_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>{p.label}</option>
            ))}
          </select>
        </div>

        <div className="field-row">
          <div className="field-group">
            <label className="field-label" htmlFor="ode-tend">Final Time t_end</label>
            <input id="ode-tend" type="number" step="0.5" value={tEnd} onChange={(e) => setTEnd(Number(e.target.value))} />
          </div>
          <div className="field-group">
            <label className="field-label" htmlFor="ode-steps">Fixed Steps n (≤4000)</label>
            <input
              id="ode-steps"
              type="number"
              min={1}
              max={STUDIO_LIMITS.ODE_STEPS_MAX}
              value={nSteps}
              onChange={(e) => setNSteps(Number(e.target.value))}
            />
          </div>
        </div>

        {presetId === "decay" || presetId === "harmonic" ? (
          <div className="field-group">
            <label className="field-label" htmlFor="ode-param">
              {presetId === "decay" ? "Decay rate λ" : "Angular frequency ω"}
            </label>
            <input id="ode-param" type="number" step="0.25" value={paramA} onChange={(e) => setParamA(Number(e.target.value))} />
          </div>
        ) : null}

        <div className="callout">
          <strong>Scope Note:</strong> NUMERION provides explicit fixed-step <code className="mono">euler</code>,{" "}
          <code className="mono">rk2</code>, and <code className="mono">rk4</code> only. Adaptive stepping and
          built-in event detection are intentionally out of scope.
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn-primary"
            onClick={runComputation}
            disabled={running}
            data-testid="btn-run-ode"
          >
            {running ? "Integrating..." : "Integrate IVP"}
          </button>
          <button type="button" className="btn-secondary" onClick={() => selectPreset("harmonic")}>Reset</button>
        </div>

        {result ? (
          <div className="btn-row">
            <button type="button" className="btn-secondary" onClick={exportCsv}>Export RK4 CSV</button>
            <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_ode.json", result)}>
              Export JSON
            </button>
          </div>
        ) : null}
      </div>

      <div className="controls-stack">
        <DiagnosticBanner error={error} context="numerion.ode" />
        {!result ? (
          <div className="panel">
            <h3>Ready to compute with <code className="mono">numerion.ode</code></h3>
            <p style={{ color: "var(--text-secondary)" }}>
              Run the 2D Harmonic Oscillator to view phase-space energy drift across Euler, RK2, and RK4, or select
              <strong> Finite-Time Blow-Up</strong> to inspect NUMERION&apos;s partial failure-prefix trajectory and
              <code className="mono">ODETerminationReason</code>.
            </p>
          </div>
        ) : (
          <>
            <div className="panel">
              <div className="panel-header">
                <h3>Solver Diagnostics &amp; Callback Counts (h = {result.h.toFixed(5)})</h3>
              </div>
              <div className="table-wrap">
                <table className="sci-table" data-testid="ode-results-table">
                  <thead>
                    <tr>
                      <th>Solver</th>
                      <th>Status</th>
                      <th>Steps Taken</th>
                      <th>RHS Callbacks</th>
                      <th>End ‖e‖₂ / Max ‖e‖₂</th>
                      <th>Per-Component Max |eⱼ|</th>
                      <th>Termination Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.solvers.map((s) => (
                      <tr key={s.method}>
                        <td className="mono">{s.method}</td>
                        <td>
                          <span className={`tag ${s.success ? "ok" : "err"}`}>
                            {s.success ? "COMPLETED" : "PREFIX ONLY"}
                          </span>
                        </td>
                        <td className="num">{s.steps_taken} / {s.steps_requested}</td>
                        <td className="num">{s.function_evaluations}</td>
                        <td className="num">
                          {s.end_l2_error !== null && s.max_l2_error !== null
                            ? `${s.end_l2_error.toExponential(3)} / ${s.max_l2_error.toExponential(3)}`
                            : "—"}
                        </td>
                        <td className="mono" style={{ fontSize: "0.75rem" }}>
                          {s.per_component_max_errors
                            ? s.per_component_max_errors
                                .map((errVal, idx) => `${result.stateLabels[idx] ?? `y${idx}`}: ${errVal.toExponential(2)}`)
                                .join(" · ")
                            : "—"}
                        </td>
                        <td className="mono" style={{ fontSize: "0.78rem" }}>{s.termination_reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3>Trajectory: {result.stateLabels[0]}</h3>
              </div>
              <SciPlot
                theme={theme}
                data={[
                  ...(result.exactT && result.exactY
                    ? [{ x: result.exactT, y: result.exactY[0], type: "scatter", mode: "lines", name: "Analytical Reference", line: { dash: "dash", width: 1.5 } }]
                    : []),
                  ...result.solvers.map((s) => ({
                    x: s.t,
                    y: s.y[0],
                    type: "scatter",
                    mode: "lines",
                    name: `NUMERION ${s.method}${s.success ? "" : " (failure prefix)"}`,
                    line: { width: 2 },
                  })),
                ]}
                layout={{ xaxis: { title: "t" }, yaxis: { title: result.stateLabels[0] } }}
                height={310}
                ariaLabel="ODE numerical trajectory comparison"
              />
            </div>

            {result.dimension === 2 ? (
              <div className="panel">
                <div className="panel-header">
                  <h3>2D Phase Portrait</h3>
                </div>
                <SciPlot
                  theme={theme}
                  data={result.solvers.map((s) => ({
                    x: s.y[0],
                    y: s.y[1],
                    type: "scatter",
                    mode: "lines",
                    name: `NUMERION ${s.method}`,
                    line: { width: 2 },
                  }))}
                  layout={{
                    xaxis: { title: result.stateLabels[0] },
                    yaxis: { title: result.stateLabels[1], scaleanchor: "x" },
                  }}
                  height={320}
                  ariaLabel="2D ODE phase portrait"
                />
              </div>
            ) : null}
          </>
        )}
      </div>
    </div>
  );
}
