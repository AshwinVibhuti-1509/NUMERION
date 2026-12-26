import { MathFormula } from "../components/MathFormula";
import type { LabId, NavSection } from "../engine/types";
import type { EngineState } from "../engine/workerManager";

interface HomePageProps {
  engineState: EngineState;
  onNavigate: (section: NavSection, lab?: LabId) => void;
}

const LAB_CARDS: Array<{ id: LabId; num: string; title: string; summary: string; tex: string }> = [
  {
    id: "roots",
    num: "LAB 01",
    title: "Root Finding",
    summary: "Bisection, Newton, and Secant with live iteration traces, termination reasons, and evaluation counts.",
    tex: "f(x^*) = 0",
  },
  {
    id: "integration",
    num: "LAB 02",
    title: "Numerical Integration",
    summary: "Composite trapezoidal and Simpson quadrature with geometric subdivisions and refinement convergence.",
    tex: "\\int_a^b f(x)\\,dx",
  },
  {
    id: "linalg",
    num: "LAB 03",
    title: "Linear Algebra",
    summary: "Partial-pivoting PA=LU factorization, triangular factors, residuals, normalized backward error, and reusable LU.",
    tex: "PA = LU",
  },
  {
    id: "interpolation",
    num: "LAB 04",
    title: "Interpolation",
    summary: "Second-form barycentric interpolation comparing equidistant vs. Chebyshev-Lobatto nodes and Runge error.",
    tex: "p(x_j) = y_j",
  },
  {
    id: "ode",
    num: "LAB 05",
    title: "Differential Equations",
    summary: "Explicit fixed-step Euler, Midpoint RK2, and Classical RK4 with phase portraits and failure-prefix diagnostics.",
    tex: "y' = f(t, y)",
  },
  {
    id: "stability",
    num: "LAB 06",
    title: "Numerical Stability",
    summary: "Complex-plane stability polynomials R₁, R₂, R₄ paired with live Dahlquist step-size experiments.",
    tex: "|R(h\\lambda)| \\le 1",
  },
];

export function HomePage({ engineState, onNavigate }: HomePageProps) {
  return (
    <div className="controls-stack" data-testid="page-home">
      <section className="panel">
        <div className="eyebrow">PROJECT FORGE · NUMERION 0.5.0-dev · STUDIO 1.0.0-preview</div>
        <h1>Interactive Scientific Laboratory for First-Principles Numerical Analysis</h1>
        <p style={{ color: "var(--text-secondary)", maxWidth: "78ch", fontSize: "1.02rem" }}>
          NUMERION Studio executes the frozen <code className="mono">numerion</code> Python numerical library directly
          in your browser via a dedicated Pyodide Web Worker—without rewriting the numerical engine in JavaScript and
          without requiring a server-side compute backend.
        </p>

        <div className="callout warn" style={{ maxWidth: "82ch" }}>
          <strong>Development Status Disclosure:</strong> The 10-file Python computational core is frozen and accepted
          from M03-R2, while M05-R2 release verification remains <em>partial</em> (Python 3.12, NumPy 2.1.x, and OS-level
          network-denial gates are unexecuted on the Windows 11 development host). NUMERION is{" "}
          <strong>not</strong> a fully verified 1.0 release.
        </div>

        <div className="btn-row" style={{ marginTop: "1rem" }}>
          <button
            type="button"
            className="btn-primary"
            onClick={() => onNavigate("labs", "roots")}
            data-testid="cta-open-labs"
          >
            Open Laboratories
          </button>
          <button type="button" className="btn-secondary" onClick={() => onNavigate("applied")}>
            Applied Science Case Studies
          </button>
          <button type="button" className="btn-secondary" onClick={() => onNavigate("academy")}>
            Explore Academy
          </button>
          <button type="button" className="btn-secondary" onClick={() => onNavigate("benchmarks")}>
            Measured Benchmarks
          </button>
        </div>
      </section>

      <section className="metric-grid">
        <div className="metric-card">
          <div className="metric-label">Computational Engine</div>
          <div className="metric-value">NUMERION 0.5.0.dev0 (Frozen)</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Browser Runtime</div>
          <div className="metric-value">
            {engineState.runtimeInfo
              ? `Pyodide ${engineState.runtimeInfo.pyodideVersion} (Py ${engineState.runtimeInfo.pythonVersion})`
              : "Pyodide 0.29.5 (On-Demand Worker)"}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Public Numerical API</div>
          <div className="metric-value">19 Verified Entry Points</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">M05-R2 Test Evidence</div>
          <div className="metric-value">289 Passed · 0 Failed · 1 Skip</div>
        </div>
      </section>

      <section>
        <div className="panel-header">
          <h2>Six Interactive Laboratories</h2>
          <span className="tag">Real Python Execution via Dedicated Web Worker</span>
        </div>
        <div className="cards-grid">
          {LAB_CARDS.map((card) => (
            <article className="panel" key={card.id} style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "0.75rem" }}>
              <div>
                <div className="eyebrow">{card.num}</div>
                <h3 style={{ marginBottom: "0.35rem" }}>{card.title}</h3>
                <MathFormula tex={card.tex} display />
                <p style={{ color: "var(--text-secondary)", fontSize: "0.88rem", margin: "0.4rem 0 0" }}>
                  {card.summary}
                </p>
              </div>
              <div>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => onNavigate("labs", card.id)}
                >
                  Launch {card.title}
                </button>
              </div>
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}
