import type { EngineState } from "../engine/workerManager";

interface EngineStatusBarProps {
  state: EngineState;
  onInitialize: () => void;
  onRecover: () => void;
}

export function EngineStatusBar({ state, onInitialize, onRecover }: EngineStatusBarProps) {
  const dotClass =
    state.phase === "ready"
      ? "ready"
      : state.phase === "error"
        ? "error"
        : state.phase === "idle"
          ? ""
          : "loading";

  return (
    <div className="status-bar" aria-live="polite" data-testid="engine-status-bar">
      <div className="status-bar-inner">
        <div className="status-pill">
          <span className={`status-dot ${dotClass}`} />
          <strong>NUMERION Python Worker:</strong>
          <span data-testid="engine-status-detail">{state.detail}</span>
          {state.runtimeInfo ? (
            <span className="tag ok" data-testid="engine-runtime-badge">
              Pyodide {state.runtimeInfo.pyodideVersion} · Py {state.runtimeInfo.pythonVersion} ·
              NumPy {state.runtimeInfo.numpyVersion} · NUMERION {state.runtimeInfo.numerionVersion}
            </span>
          ) : null}
        </div>
        <div className="btn-row">
          {state.phase === "idle" || state.phase === "error" ? (
            <button
              type="button"
              className="btn-secondary"
              onClick={onInitialize}
              data-testid="btn-init-engine"
            >
              Initialize Python Engine
            </button>
          ) : null}
          <button
            type="button"
            className="btn-danger"
            onClick={onRecover}
            data-testid="btn-recover-worker"
            title="Terminate current Web Worker and start a clean instance"
          >
            Terminate &amp; Recover Worker
            {state.recoveryCount > 0 ? ` (${state.recoveryCount})` : ""}
          </button>
        </div>
      </div>
    </div>
  );
}
