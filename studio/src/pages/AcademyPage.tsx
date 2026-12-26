import { useState } from "react";
import { MathFormula } from "../components/MathFormula";
import { ACADEMY_MODULES, NOTEBOOK_CATALOGUE } from "../data/academyContent";

export function AcademyPage() {
  const [selectedId, setSelectedId] = useState(ACADEMY_MODULES[0].id);
  const [showHint, setShowHint] = useState(false);

  const mod = ACADEMY_MODULES.find((m) => m.id === selectedId) ?? ACADEMY_MODULES[0];

  return (
    <div className="controls-stack" data-testid="page-academy">
      <div className="panel">
        <div className="eyebrow">NUMERION Academy — First-Principles Curriculum</div>
        <h1>Mathematical Derivations, Exercises &amp; Scientific Notebooks</h1>
        <p style={{ color: "var(--text-secondary)", maxWidth: "78ch" }}>
          Integrated directly from NUMERION&apos;s <code className="mono">learning/</code> curriculum (M01–M03) and
          canonical 10-notebook Scientific Studio. Preserves the historical independent-implementation exercises
          alongside failure-mode investigations and direct source-module mappings.
        </p>
      </div>

      <div className="lab-shell">
        <aside className="lab-sidebar" aria-label="Academy modules">
          {ACADEMY_MODULES.map((m) => (
            <button
              key={m.id}
              type="button"
              className={`lab-tab-btn ${m.id === selectedId ? "active" : ""}`}
              onClick={() => {
                setSelectedId(m.id);
                setShowHint(false);
              }}
            >
              <span className="lab-tab-num">{m.milestone} · {m.sourceModule}</span>
              <span>{m.title}</span>
            </button>
          ))}
        </aside>

        <div className="controls-stack">
          <div className="panel">
            <div className="panel-header">
              <div>
                <div className="eyebrow">{mod.milestone} Curriculum · Source: {mod.sourceModule}</div>
                <h2>{mod.title}</h2>
              </div>
              <span className="tag">{mod.sourceModule}</span>
            </div>

            <MathFormula tex={mod.formulaTex} display />

            <h3>Mathematical Derivation</h3>
            <p>{mod.derivation}</p>

            <h3>Algorithmic Pseudocode</h3>
            <pre
              className="mono"
              style={{
                background: "var(--bg-canvas)",
                border: "1px solid var(--border-subtle)",
                borderRadius: "5px",
                padding: "0.85rem",
                overflowX: "auto",
                fontSize: "0.82rem",
              }}
            >
              {mod.pseudocode}
            </pre>

            <h3>Computational Complexity</h3>
            <p>{mod.complexity}</p>

            <h3>Worked Example</h3>
            <p>{mod.workedExample}</p>

            <div className="callout warn">
              <strong>Numerical Failure Investigation:</strong> {mod.failureInvestigation}
            </div>

            <div className="callout">
              <strong>Preserved Independent Implementation Exercise:</strong>
              <p style={{ margin: "0.35rem 0" }}>{mod.exercisePrompt}</p>
              <button type="button" className="btn-secondary" onClick={() => setShowHint((h) => !h)}>
                {showHint ? "Hide Verification Hint" : "Show Verification Hint"}
              </button>
              {showHint ? <p style={{ marginTop: "0.5rem", color: "var(--accent-secondary)" }}>{mod.exerciseHint}</p> : null}
            </div>
          </div>

          <div className="panel">
            <div className="panel-header">
              <h3>Canonical Scientific Notebook Catalogue (10 Notebooks)</h3>
              <span className="tag">M04-R1 / M05 Verified</span>
            </div>
            <div className="table-wrap">
              <table className="sci-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Title</th>
                    <th>Repository Path</th>
                    <th>NUMERION Modules</th>
                  </tr>
                </thead>
                <tbody>
                  {NOTEBOOK_CATALOGUE.map((nb) => (
                    <tr key={nb.id}>
                      <td className="mono">{nb.id}</td>
                      <td>{nb.title}</td>
                      <td className="mono" style={{ fontSize: "0.78rem" }}>{nb.file}</td>
                      <td className="mono" style={{ fontSize: "0.78rem" }}>{nb.modules}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
