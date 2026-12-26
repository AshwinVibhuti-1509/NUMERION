import { useState } from "react";
import { DiagnosticBanner } from "../components/DiagnosticBanner";
import { MathFormula } from "../components/MathFormula";
import { SciPlot } from "../components/SciPlot";
import { downloadJson } from "../engine/export";
import type {
  AppliedRCResult,
  AppliedSensorResult,
  AppliedThermalResult,
  NumerionDiagnosticError,
  ThemeMode,
} from "../engine/types";
import { workerManager } from "../engine/workerManager";

type CaseId = "rc" | "sensor" | "thermal";

export function AppliedSciencePage({ theme }: { theme: ThemeMode }) {
  const [active, setActive] = useState<CaseId>("rc");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<NumerionDiagnosticError | null>(null);

  // RC Circuit params
  const [R, setR] = useState(1000);
  const [C, setC] = useState(0.001);
  const [V0, setV0] = useState(5.0);
  const [vTh, setVTh] = useState(1.0);
  const [rcRes, setRcRes] = useState<AppliedRCResult | null>(null);

  // Sensor params
  const [sNodes, setSNodes] = useState(9);
  const [vObs, setVObs] = useState(1.15);
  const [noiseSigma, setNoiseSigma] = useState(0.005);
  const [sensorRes, setSensorRes] = useState<AppliedSensorResult | null>(null);

  // Thermal params
  const [tAmb, setTAmb] = useState(25.0);
  const [gFin, setGFin] = useState(3.5);
  const [qDie, setQDie] = useState(45.0);
  const [qSpreader, setQSpreader] = useState(3.0);
  const [thermalRes, setThermalRes] = useState<AppliedThermalResult | null>(null);

  const runRC = async () => {
    setError(null);
    setRunning(true);
    const res = await workerManager.run<AppliedRCResult>("applied_rc", { R, C, V0, tEnd: 5.0, vThreshold: vTh });
    setRunning(false);
    if (!res.ok) setError(res.error ?? { errorType: "ExecutionError", message: "RC study failed." });
    else setRcRes(res.data ?? null);
  };

  const runSensor = async () => {
    setError(null);
    setRunning(true);
    const res = await workerManager.run<AppliedSensorResult>("applied_sensor", {
      nNodes: sNodes,
      vObs,
      deltaV: 0.002,
      noiseSigma,
    });
    setRunning(false);
    if (!res.ok) setError(res.error ?? { errorType: "ExecutionError", message: "Sensor study failed." });
    else setSensorRes(res.data ?? null);
  };

  const runThermal = async () => {
    setError(null);
    setRunning(true);
    const res = await workerManager.run<AppliedThermalResult>("applied_thermal", {
      tAmbient: tAmb,
      gFinAmbient: gFin,
      qDie,
      qSpreader,
    });
    setRunning(false);
    if (!res.ok) setError(res.error ?? { errorType: "ExecutionError", message: "Thermal study failed." });
    else setThermalRes(res.data ?? null);
  };

  return (
    <div className="controls-stack" data-testid="page-applied">
      <div className="panel">
        <div className="eyebrow">Applied Science — Accepted M04/M05 Case Studies</div>
        <h1>Interactive Scientific Case Studies</h1>
        <p style={{ color: "var(--text-secondary)", maxWidth: "78ch" }}>
          Each study executes the actual frozen <code className="mono">numerion</code> Python modules inside the browser
          Pyodide worker using the exact mathematical models from <code className="mono">examples/case_study_*.py</code>.
        </p>
        <div className="callout warn">
          <strong>Scientific Scope Disclaimer:</strong> These are synthetic educational models with idealized lumped
          parameters. They are <em>not</em> experimentally certified circuit, instrumentation, or thermal FEA design tools.
        </div>
        <div className="btn-row" style={{ marginTop: "0.75rem" }}>
          <button type="button" className={`nav-btn ${active === "rc" ? "active" : ""}`} onClick={() => setActive("rc")} data-testid="tab-case-rc">
            01 · RC Circuit Discharge
          </button>
          <button type="button" className={`nav-btn ${active === "sensor" ? "active" : ""}`} onClick={() => setActive("sensor")} data-testid="tab-case-sensor">
            02 · Synthetic Sensor Calibration
          </button>
          <button type="button" className={`nav-btn ${active === "thermal" ? "active" : ""}`} onClick={() => setActive("thermal")} data-testid="tab-case-thermal">
            03 · Lumped 4-Node Thermal Network
          </button>
        </div>
      </div>

      <DiagnosticBanner error={error} context="Applied Science" />

      {active === "rc" ? (
        <div className="lab-workspace">
          <div className="panel controls-stack">
            <h3>Case Study 01 — RC Discharge</h3>
            <MathFormula tex="\\frac{dV}{dt} = -\\frac{V}{RC}, \\quad E(t) = \\frac{1}{2}CV(t)^2" display />
            <div className="field-row">
              <div className="field-group">
                <label className="field-label" htmlFor="rc-r">Resistance R (Ω)</label>
                <input id="rc-r" type="number" value={R} min={10} max={100000} onChange={(e) => setR(Number(e.target.value))} />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor="rc-c">Capacitance C (F)</label>
                <input id="rc-c" type="number" step="0.0002" value={C} min={0.0001} max={0.05} onChange={(e) => setC(Number(e.target.value))} />
              </div>
            </div>
            <div className="field-row">
              <div className="field-group">
                <label className="field-label" htmlFor="rc-v0">Initial Voltage V₀ (V)</label>
                <input id="rc-v0" type="number" step="0.5" value={V0} min={0.5} max={50} onChange={(e) => setV0(Number(e.target.value))} />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor="rc-vth">Threshold V_th (V)</label>
                <input id="rc-vth" type="number" step="0.2" value={vTh} min={0.05} max={V0 - 0.1} onChange={(e) => setVTh(Number(e.target.value))} />
              </div>
            </div>
            <div className="btn-row">
              <button type="button" className="btn-primary" onClick={runRC} disabled={running} data-testid="btn-run-rc">
                {running ? "Simulating..." : "Run RC Simulation"}
              </button>
              {rcRes ? <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_case_rc.json", rcRes)}>Export JSON</button> : null}
            </div>
          </div>

          <div className="controls-stack">
            {rcRes ? (
              <>
                <div className="panel">
                  <div className="metric-grid">
                    <div className="metric-card">
                      <div className="metric-label">Time Constant τ = RC</div>
                      <div className="metric-value">{rcRes.tau.toExponential(3)} s</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Analytical Threshold t*</div>
                      <div className="metric-value">
                        {rcRes.tStarExact !== null ? `${rcRes.tStarExact.toFixed(6)} s` : "N/A (V_th ≥ V₀)"}
                      </div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Numerical t* (Interp + bisect)</div>
                      <div className="metric-value">
                        {rcRes.tStarInterpBisect !== null ? `${rcRes.tStarInterpBisect.toFixed(6)} s` : "Not resolved"}
                      </div>
                      {rcRes.thresholdInterpError !== null ? (
                        <div style={{ fontSize: "0.75rem", color: "var(--text-secondary)", marginTop: "0.2rem" }}>
                          |err| = {rcRes.thresholdInterpError.toExponential(2)} s
                        </div>
                      ) : null}
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Simpson Energy Error</div>
                      <div className="metric-value">{rcRes.energyErrSimp.toExponential(2)} J</div>
                    </div>
                  </div>

                  <div
                    className={`callout ${rcRes.thresholdStatus === "ok" ? "" : "warn"}`}
                    style={{ marginTop: "0.75rem" }}
                    data-testid="rc-threshold-note"
                  >
                    <strong>Threshold Diagnostic ({rcRes.thresholdStatus}):</strong> {rcRes.thresholdNote}
                  </div>

                  <div className="table-wrap" style={{ marginTop: "0.75rem" }}>
                    <table className="sci-table" data-testid="rc-solver-table">
                      <thead>
                        <tr>
                          <th>Solver</th>
                          <th>Grid Status (n = 80)</th>
                          <th>h / τ</th>
                          <th>Steps</th>
                          <th>Latest Observed Order (empirical)</th>
                          <th>Refinement Diagnostic</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(["euler", "rk2", "rk4"] as const).map((nm) => {
                          const s = rcRes.solvers[nm];
                          const validOrders = rcRes.orders[nm].filter((v): v is number => v !== null);
                          const latestOrder = validOrders.length > 0 ? validOrders[validOrders.length - 1] : null;
                          return (
                            <tr key={nm}>
                              <td className="mono">{nm}</td>
                              <td>
                                <span className={`tag ${s.success && s.stable ? "ok" : "warn"}`}>
                                  {!s.success ? "PREFIX ONLY" : s.stable ? "STABLE" : "UNSTABLE"}
                                </span>
                              </td>
                              <td className="num">{s.stabilityRatio.toPrecision(3)}</td>
                              <td className="num">{s.stepsTaken} / {s.stepsRequested}</td>
                              <td className="num">{latestOrder !== null ? latestOrder.toFixed(2) : "—"}</td>
                              <td style={{ fontSize: "0.78rem", color: "var(--text-secondary)" }}>
                                {rcRes.orderStatus[nm]}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                  <p
                    style={{ marginTop: "0.5rem", fontSize: "0.78rem", color: "var(--text-secondary)" }}
                    data-testid="rc-order-note"
                  >
                    Observed orders are empirical refinement measurements: endpoint-error ratios between consecutive
                    completed stable grids (n = 10, 20, 40, 80) for this one problem. They are not proof of asymptotic
                    convergence and can differ from a method&apos;s theoretical order on coarse grids or near the rounding floor.
                  </p>
                </div>
                <div className="panel">
                  <SciPlot
                    theme={theme}
                    data={[
                      { x: rcRes.tExact, y: rcRes.vExact, type: "scatter", mode: "lines", name: "Exact V(t) [V]", line: { dash: "dash" } },
                      {
                        x: rcRes.solvers.euler.t,
                        y: rcRes.solvers.euler.v,
                        type: "scatter",
                        mode: "lines",
                        name: `NUMERION Euler${rcRes.solvers.euler.success ? "" : " (prefix)"}`,
                      },
                      {
                        x: rcRes.solvers.rk2.t,
                        y: rcRes.solvers.rk2.v,
                        type: "scatter",
                        mode: "lines",
                        name: `NUMERION RK2${rcRes.solvers.rk2.success ? "" : " (prefix)"}`,
                      },
                      {
                        x: rcRes.solvers.rk4.t,
                        y: rcRes.solvers.rk4.v,
                        type: "scatter",
                        mode: "lines",
                        name: `NUMERION RK4${rcRes.solvers.rk4.success ? "" : " (prefix)"}`,
                      },
                    ]}
                    layout={{ xaxis: { title: "Time t [s]" }, yaxis: { title: "Voltage V(t) [V]" } }}
                    height={320}
                    ariaLabel="RC capacitor discharge voltage trajectories"
                  />
                </div>
              </>
            ) : (
              <div className="panel">
                <p style={{ color: "var(--text-secondary)" }}>Click <strong>Run RC Simulation</strong> to compute Euler/RK2/RK4 trajectories, threshold-crossing inversion, and Simpson energy conservation.</p>
              </div>
            )}
          </div>
        </div>
      ) : active === "sensor" ? (
        <div className="lab-workspace">
          <div className="panel controls-stack">
            <h3>Case Study 02 — Sensor Calibration</h3>
            <MathFormula tex="V(T) = 0.5 + 0.01 T + 2\\times 10^{-5} T^2, \\quad T \\in [0, 100]\\,^\\circ\\text{C}" display />
            <div className="field-group">
              <label className="field-label" htmlFor="sen-n">Calibration Nodes (3–21)</label>
              <input id="sen-n" type="number" min={3} max={21} value={sNodes} onChange={(e) => setSNodes(Number(e.target.value))} />
            </div>
            <div className="field-row">
              <div className="field-group">
                <label className="field-label" htmlFor="sen-v">Observed V_obs (V)</label>
                <input id="sen-v" type="number" step="0.05" min={0.55} max={1.65} value={vObs} onChange={(e) => setVObs(Number(e.target.value))} />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor="sen-sig">Synthetic Noise σ (V)</label>
                <input id="sen-sig" type="number" step="0.001" min={0} max={0.02} value={noiseSigma} onChange={(e) => setNoiseSigma(Number(e.target.value))} />
              </div>
            </div>
            <div className="btn-row">
              <button type="button" className="btn-primary" onClick={runSensor} disabled={running} data-testid="btn-run-sensor">
                {running ? "Calibrating..." : "Run Calibration Study"}
              </button>
              {sensorRes ? <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_case_sensor.json", sensorRes)}>Export JSON</button> : null}
            </div>
          </div>

          <div className="controls-stack">
            {sensorRes ? (
              <>
                <div className="panel">
                  <div className="metric-grid">
                    <div className="metric-card">
                      <div className="metric-label">Inverted T(V_obs) via bisect</div>
                      <div className="metric-value">{sensorRes.tInverted.toFixed(6)} °C</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Inversion |Error|</div>
                      <div className="metric-value">{sensorRes.invErr.toExponential(2)} °C</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Noisy Equidistant Max |Err|</div>
                      <div className="metric-value">{sensorRes.maxErrNoisyEq.toExponential(2)} V</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Noisy Chebyshev Max |Err|</div>
                      <div className="metric-value">{sensorRes.maxErrNoisyCh.toExponential(2)} V</div>
                    </div>
                  </div>
                  <div className="callout">
                    <strong>Not a Denoising Filter:</strong> High-degree polynomial interpolation passes through noisy
                    samples and amplifies edge oscillations (especially on equidistant nodes). Out-of-range query{" "}
                    <code className="mono">T = 110 °C</code> raises <code className="mono">{sensorRes.extrapolationError.errorType}</code>.
                  </div>
                </div>
                <div className="panel">
                  <SciPlot
                    theme={theme}
                    data={[
                      { x: sensorRes.tEval, y: sensorRes.vTrue, type: "scatter", mode: "lines", name: "Exact V(T) [V]", line: { dash: "dash" } },
                      { x: sensorRes.tEval, y: sensorRes.vNoisyEq, type: "scatter", mode: "lines", name: "Noisy 15-node Equidistant" },
                      { x: sensorRes.tEval, y: sensorRes.vNoisyCh, type: "scatter", mode: "lines", name: "Noisy 15-node Chebyshev-Lobatto" },
                    ]}
                    layout={{ xaxis: { title: "Temperature T [°C]" }, yaxis: { title: "Sensor Output V [V]" } }}
                    height={320}
                    ariaLabel="Synthetic sensor calibration curves"
                  />
                </div>
              </>
            ) : (
              <div className="panel">
                <p style={{ color: "var(--text-secondary)" }}>Click <strong>Run Calibration Study</strong> to compare equidistant vs. Chebyshev-Lobatto calibration, bisect inversion, and noisy interpolation amplification.</p>
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="lab-workspace">
          <div className="panel controls-stack">
            <h3>Case Study 03 — Lumped Thermal Network</h3>
            <MathFormula tex="G T = q + g_{\\text{amb}} T_{\\text{amb}}, \\quad C \\frac{dT}{dt} = q + g_{\\text{amb}} T_{\\text{amb}} - G T" display />
            <div className="field-row">
              <div className="field-group">
                <label className="field-label" htmlFor="th-die">Die Load q₀ (W)</label>
                <input id="th-die" type="number" value={qDie} min={1} max={200} onChange={(e) => setQDie(Number(e.target.value))} />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor="th-sp">Spreader Load q₁ (W)</label>
                <input id="th-sp" type="number" value={qSpreader} min={0} max={50} onChange={(e) => setQSpreader(Number(e.target.value))} />
              </div>
            </div>
            <div className="field-row">
              <div className="field-group">
                <label className="field-label" htmlFor="th-amb">Ambient T_amb (°C)</label>
                <input id="th-amb" type="number" value={tAmb} min={0} max={60} onChange={(e) => setTAmb(Number(e.target.value))} />
              </div>
              <div className="field-group">
                <label className="field-label" htmlFor="th-gfin">Fin Conductance g_fin (W/K)</label>
                <input id="th-gfin" type="number" step="0.25" value={gFin} min={0.5} max={15} onChange={(e) => setGFin(Number(e.target.value))} />
              </div>
            </div>
            <div className="btn-row">
              <button type="button" className="btn-primary" onClick={runThermal} disabled={running} data-testid="btn-run-thermal">
                {running ? "Solving..." : "Run Thermal Network"}
              </button>
              {thermalRes ? <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_case_thermal.json", thermalRes)}>Export JSON</button> : null}
            </div>
          </div>

          <div className="controls-stack">
            {thermalRes ? (
              <>
                <div className="panel">
                  <div className="metric-grid">
                    <div className="metric-card">
                      <div className="metric-label">Steady Die Temp</div>
                      <div className="metric-value">{thermalRes.steadyNominal[0].toFixed(2)} °C</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">−25% Fin Cond. Rise</div>
                      <div className="metric-value">+{thermalRes.dieTempRiseDegraded.toFixed(2)} °C</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Energy Balance (In / Out)</div>
                      <div className="metric-value">{thermalRes.heatInputW.toFixed(1)} W / {thermalRes.heatRejectedW.toFixed(1)} W</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">RK4 RHS Evals</div>
                      <div className="metric-value">{thermalRes.rk4Evals}</div>
                    </div>
                  </div>
                </div>
                <div className="panel">
                  <SciPlot
                    theme={theme}
                    data={thermalRes.nodeNames.map((nm, idx) => ({
                      x: thermalRes.transientT,
                      y: thermalRes.transientY[idx],
                      type: "scatter",
                      mode: "lines",
                      name: `${nm} [°C]`,
                      line: { width: 2 },
                    }))}
                    layout={{ xaxis: { title: "Time t [s]" }, yaxis: { title: "Temperature [°C]" } }}
                    height={320}
                    ariaLabel="Lumped 4-node thermal network transient response"
                  />
                </div>
              </>
            ) : (
              <div className="panel">
                <p style={{ color: "var(--text-secondary)" }}>Click <strong>Run Thermal Network</strong> to solve steady-state scenarios with reusable LU factorization and integrate the 4-node transient via RK4.</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
