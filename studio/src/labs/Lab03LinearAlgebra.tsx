import { useState } from "react";
import { DiagnosticBanner } from "../components/DiagnosticBanner";
import { MathFormula } from "../components/MathFormula";
import { downloadJson } from "../engine/export";
import type { LinearAlgebraLabResult, NumerionDiagnosticError } from "../engine/types";
import { validateSquareMatrix } from "../engine/validation";
import { workerManager } from "../engine/workerManager";

const MATRIX_PRESETS: Record<string, { label: string; A: number[][]; b: number[] }> = {
  tridiag: {
    label: "3×3 Tridiagonal SPD (x = [1, 1, 1])",
    A: [
      [4, 1, 0],
      [1, 4, 1],
      [0, 1, 4],
    ],
    b: [5, 6, 5],
  },
  pivot_needed: {
    label: "3×3 Zero Leading Pivot (Requires Row Swap)",
    A: [
      [0, 2, 1],
      [3, -1, 2],
      [1, 4, -3],
    ],
    b: [3, 4, 2],
  },
  hilbert4: {
    label: "4×4 Hilbert Matrix (Ill-Conditioned)",
    A: [
      [1, 1 / 2, 1 / 3, 1 / 4],
      [1 / 2, 1 / 3, 1 / 4, 1 / 5],
      [1 / 3, 1 / 4, 1 / 5, 1 / 6],
      [1 / 4, 1 / 5, 1 / 6, 1 / 7],
    ],
    b: [25 / 12, 77 / 60, 57 / 60, 319 / 420],
  },
  singular: {
    label: "3×3 Exactly Singular Matrix (Error Demo)",
    A: [
      [1, 2, 3],
      [2, 4, 6],
      [1, 1, 1],
    ],
    b: [1, 2, 3],
  },
};

export function Lab03LinearAlgebra() {
  const [presetKey, setPresetKey] = useState("tridiag");
  const [A, setA] = useState<number[][]>(MATRIX_PRESETS.tridiag.A.map((r) => [...r]));
  const [b, setB] = useState<number[]>([...MATRIX_PRESETS.tridiag.b]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<NumerionDiagnosticError | null>(null);
  const [result, setResult] = useState<LinearAlgebraLabResult | null>(null);

  const loadPreset = (key: string) => {
    setPresetKey(key);
    const p = MATRIX_PRESETS[key];
    setA(p.A.map((r) => [...r]));
    setB([...p.b]);
    setError(null);
  };

  const updateA = (i: number, j: number, val: number) => {
    setA((prev) => prev.map((row, r) => (r === i ? row.map((c, col) => (col === j ? val : c)) : row)));
  };

  const updateB = (i: number, val: number) => {
    setB((prev) => prev.map((v, idx) => (idx === i ? val : v)));
  };

  const runSolve = async () => {
    setError(null);
    const chk = validateSquareMatrix(A, b);
    if (!chk.valid) {
      setError({ errorType: "InputValidationError", message: chk.error! });
      return;
    }
    setRunning(true);
    const res = await workerManager.run<LinearAlgebraLabResult>("linalg", { A, b });
    setRunning(false);
    if (!res.ok) {
      setError(res.error ?? { errorType: "ExecutionError", message: "Linear algebra execution failed." });
      return;
    }
    setResult(res.data ?? null);
  };

  const renderMatrix = (mat: number[][], title: string) => (
    <div style={{ flex: "1 1 200px" }}>
      <div className="eyebrow">{title}</div>
      <div className="table-wrap">
        <table className="sci-table">
          <tbody>
            {mat.map((row, i) => (
              <tr key={i}>
                {row.map((val, j) => (
                  <td key={j} className="num">{Number(val).toFixed(4)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );

  return (
    <div className="lab-workspace" data-testid="lab-linalg">
      <div className="panel controls-stack">
        <div>
          <div className="eyebrow">Laboratory 03</div>
          <h2>Linear Algebra</h2>
          <MathFormula tex="PA = LU, \quad Ax = b" display />
        </div>

        <div className="field-group">
          <label className="field-label" htmlFor="la-preset">Matrix Preset</label>
          <select id="la-preset" value={presetKey} onChange={(e) => loadPreset(e.target.value)}>
            {Object.entries(MATRIX_PRESETS).map(([k, v]) => (
              <option key={k} value={k}>{v.label}</option>
            ))}
          </select>
        </div>

        <div className="field-group">
          <span className="field-label">Matrix A ({A.length}×{A.length})</span>
          <div className="matrix-grid" style={{ gridTemplateColumns: `repeat(${A.length}, 1fr)` }}>
            {A.map((row, i) =>
              row.map((val, j) => (
                <input
                  key={`${i}-${j}`}
                  type="number"
                  step="any"
                  aria-label={`A[${i + 1},${j + 1}]`}
                  value={val}
                  onChange={(e) => updateA(i, j, Number(e.target.value))}
                />
              )),
            )}
          </div>
        </div>

        <div className="field-group">
          <span className="field-label">Right-Hand Side b</span>
          <div className="matrix-grid" style={{ gridTemplateColumns: `repeat(${b.length}, 1fr)` }}>
            {b.map((val, i) => (
              <input
                key={i}
                type="number"
                step="any"
                aria-label={`b[${i + 1}]`}
                value={val}
                onChange={(e) => updateB(i, Number(e.target.value))}
              />
            ))}
          </div>
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn-primary"
            onClick={runSolve}
            disabled={running}
            data-testid="btn-run-linalg"
          >
            {running ? "Factorizing..." : "Factorize & Solve"}
          </button>
          <button type="button" className="btn-secondary" onClick={() => loadPreset("tridiag")}>Reset</button>
        </div>

        {result ? (
          <button type="button" className="btn-secondary" onClick={() => downloadJson("numerion_linalg.json", result)}>
            Export JSON
          </button>
        ) : null}
      </div>

      <div className="controls-stack">
        <DiagnosticBanner error={error} context="numerion.linalg" />
        {!result ? (
          <div className="panel">
            <h3>Ready to compute with <code className="mono">numerion.linalg</code></h3>
            <p style={{ color: "var(--text-secondary)" }}>
              Executes <code className="mono">lu_factor</code>, <code className="mono">forward_substitute</code>,{" "}
              <code className="mono">backward_substitute</code>, <code className="mono">lu_solve</code>, and{" "}
              <code className="mono">gaussian_solve</code> without calling <code className="mono">numpy.linalg.solve</code>.
            </p>
          </div>
        ) : !result.luOk ? (
          <DiagnosticBanner error={result.luError ?? null} context="lu_factor" />
        ) : (
          <>
            <div className="panel">
              <div className="panel-header">
                <h3>Solution &amp; Backward-Error Diagnostics</h3>
                <span className={`tag ${result.nearSingular ? "warn" : "ok"}`}>
                  {result.nearSingular ? "NEAR-SINGULAR PIVOT" : "FACTORIZED"}
                </span>
              </div>
              <div className="metric-grid" data-testid="linalg-metrics">
                <div className="metric-card">
                  <div className="metric-label">Pivot Permutation P</div>
                  <div className="metric-value">[{result.pivots?.join(", ")}] ({result.swapCount} swaps)</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Residual ||b − Ax||∞</div>
                  <div className="metric-value">{result.residualInfNorm?.toExponential(3)}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">Norm. Backward Error</div>
                  <div className="metric-value">{result.normalizedBackwardError?.toExponential(3)}</div>
                </div>
                <div className="metric-card">
                  <div className="metric-label">NumPy κ₂(A) Ref</div>
                  <div className="metric-value">{result.condEstimate ? result.condEstimate.toExponential(2) : "—"}</div>
                </div>
              </div>
              <div className="callout warn">
                <strong>Conditioning Caution:</strong> A small residual <MathFormula tex="\|b - A\hat{x}\|_\infty" /> or small
                normalized backward error does <em>not</em> by itself establish small forward error{" "}
                <MathFormula tex="\|\hat{x} - x\| / \|x\|" /> when the matrix condition number <MathFormula tex="\kappa(A)" /> is large
                (try the 4×4 Hilbert preset above).
              </div>
              <p className="mono" style={{ fontSize: "0.84rem" }}>
                <strong>x (lu_solve):</strong> [{result.luSolution?.map((v) => v.toPrecision(10)).join(", ")}]
              </p>
            </div>

            <div className="panel">
              <div className="panel-header">
                <h3>Triangular Factors L and U (<MathFormula tex="A[\text{pivots}, :] = LU" />)</h3>
              </div>
              <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap" }}>
                {result.L ? renderMatrix(result.L, "Lower Factor L (unit diagonal)") : null}
                {result.U ? renderMatrix(result.U, "Upper Factor U") : null}
              </div>
            </div>

            {result.multiRhsDemo ? (
              <div className="panel">
                <div className="panel-header">
                  <h3>Reusable LU Factorization Across Multiple RHS Vectors</h3>
                  <span className="tag">1 lu_factor + 3 lu_solve calls</span>
                </div>
                <div className="table-wrap">
                  <table className="sci-table">
                    <thead>
                      <tr>
                        <th>RHS Variant</th>
                        <th>Solution x</th>
                        <th>Residual ∞-Norm</th>
                        <th>Norm. Backward Error</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.multiRhsDemo.map((row) => (
                        <tr key={row.label}>
                          <td>{row.label}</td>
                          <td className="mono">[{row.solution.map((v) => v.toFixed(5)).join(", ")}]</td>
                          <td className="num">{row.residualInfNorm.toExponential(2)}</td>
                          <td className="num">{row.normalizedBackwardError.toExponential(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : null}
          </>
        )}
      </div>
    </div>
  );
}
