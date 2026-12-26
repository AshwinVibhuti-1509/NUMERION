import type { NumerionDiagnosticError } from "../engine/types";

interface DiagnosticBannerProps {
  error: NumerionDiagnosticError | null;
  context?: string;
}

export function DiagnosticBanner({ error, context }: DiagnosticBannerProps) {
  if (!error) return null;
  return (
    <div className="callout error" role="alert">
      <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap" }}>
        <span className="tag err">{error.errorType}</span>
        {context ? <span className="mono" style={{ fontSize: "0.78rem" }}>{context}</span> : null}
      </div>
      <p style={{ margin: "0.4rem 0 0", color: "var(--text-primary)" }}>{error.message}</p>
    </div>
  );
}
