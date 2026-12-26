const FROZEN_FILES = [
  { file: "_array_validation.py", sha256: "cb3d111595283106ef5a450b68be603f79607adc0c35126a09b634bc5f9bfcd8" },
  { file: "_validation.py", sha256: "cc97b476c9e9f4bc3b7186e71ed7d45c8ed142cecbbab7babe02bef3fe4e7b17" },
  { file: "analysis.py", sha256: "8dbe58d87bb0e15f39737f67e69fb26221f6f0d93e6bfe4e514df1c70fdc22a4" },
  { file: "exceptions.py", sha256: "0006d60d47a88e75bc152832fb74a542b8a2271cd3fe7d6e35de585532c9d1dd" },
  { file: "integration.py", sha256: "b601f151b7aca31bdf564d09bb072d9c35d78faa1fb39435b2268fc41c966704" },
  { file: "interpolation.py", sha256: "06ff2b9c486e84b2b367f2213f8ba9c4961dc52622e4296d9e306a4f423505dd" },
  { file: "linalg.py", sha256: "2d7e3170611c3a6d7b4a28cc50b10d7b4522fcd2ad47ce893e78cf81880b83b4" },
  { file: "ode.py", sha256: "cbed2512fe63a766dc6e8eb33c77757d0e6421a0b5572a5f895694d4c9672dac" },
  { file: "py.typed", sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" },
  { file: "roots.py", sha256: "f6a99aa3784fbc11c4561d13243eb40701c58431e64f00ed90fc740303fddb0a" },
];

export function AboutPage() {
  return (
    <div className="controls-stack" data-testid="page-about">
      <div className="panel">
        <div className="eyebrow">Provenance, Scope &amp; Limitations</div>
        <h1>About NUMERION &amp; Studio Verification Boundaries</h1>
        <p style={{ color: "var(--text-secondary)", maxWidth: "82ch" }}>
          <strong>NUMERION</strong> is an educational numerical methods and scientific computation library owned by
          Ashwin Vibhuti under Project Forge. <strong>NUMERION Studio</strong> (<code className="mono">1.0.0-preview</code>)
          provides an interactive browser laboratory wrapping the frozen Python library (<code className="mono">0.5.0.dev0</code>)
          through Pyodide WebAssembly Web Workers.
        </p>

        <div className="callout warn">
          <strong>Application Verification ≠ Numerical Library Release Closure:</strong> Passing browser integration
          tests in NUMERION Studio does not close the remaining M05-R2 numerical release-verification gates. NUMERION is
          in active pre-1.0 development (<code className="mono">0.5.0-dev</code>).
        </div>
      </div>

      <div className="panel">
        <h2>Retained M05-R2 Verification Limitations</h2>
        <ul style={{ paddingLeft: "1.25rem", color: "var(--text-secondary)" }}>
          <li><strong>Python 3.12 Matrix (<code className="mono">M05-G25</code>):</strong> <span className="tag warn">NOT EXECUTED</span> on the Windows 11 development host (verified on Python 3.13.17 natively and Python 3.13.2 in Pyodide 0.29.5).</li>
          <li><strong>NumPy 2.1.x Lower-Bound Matrix (<code className="mono">M05-G27</code>):</strong> <span className="tag warn">NOT EXECUTED</span> offline (verified on NumPy 2.5.5 natively and NumPy 2.2.5 in Pyodide 0.29.5).</li>
          <li><strong>OS-Level Network Denial (<code className="mono">M05-G28</code>):</strong> <span className="tag warn">NOT EXECUTED</span> — static network audit confirmed 0 calls, but OS-level network isolation was not executed.</li>
          <li><strong>Studio Runtime Assets:</strong> Default CDN Pyodide loading requires network access unless self-hosted via <code className="mono">VITE_PYODIDE_INDEX_URL</code>.</li>
          <li><strong>Numerical Scope:</strong> Explicit fixed-step ODE solvers only (no adaptive stepping, no stiff/implicit solvers, no event detection); dense real matrices only; no extrapolation in <code className="mono">BarycentricInterpolator</code>.</li>
        </ul>
      </div>

      <div className="panel">
        <div className="panel-header">
          <h2>Frozen Computational Core Fingerprints (10/10 Byte-Identical to M03-R2)</h2>
          <span className="tag ok">SHA-256 Verified</span>
        </div>
        <div className="table-wrap">
          <table className="sci-table">
            <thead>
              <tr>
                <th>Source File (<code className="mono">src/numerion/</code>)</th>
                <th>Accepted M03-R2 SHA-256</th>
              </tr>
            </thead>
            <tbody>
              {FROZEN_FILES.map((f) => (
                <tr key={f.file}>
                  <td className="mono">{f.file}</td>
                  <td className="mono" style={{ fontSize: "0.78rem" }}>{f.sha256}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <h2>AI Assistance Disclosure</h2>
        <p style={{ color: "var(--text-secondary)" }}>
          Development of NUMERION and NUMERION Studio used AI-assisted engineering (Gemini Task Mode) under explicit
          owner direction and independent supervisory review. Full provenance and verification disclosures are maintained
          in <code className="mono">AI_DISCLOSURE.md</code> in the repository root.
        </p>
      </div>
    </div>
  );
}
