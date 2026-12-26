import { STUDIO_LIMITS } from "./limits";
import type {
  NumerionDiagnosticError,
  RuntimeInfo,
  WorkerPhase,
  WorkerResponse,
} from "./types";

export const EXPECTED_WHEEL_SHA256 =
  "c1227fbed0409d9720c6b1026bb27ae6270669e7d4c83328128c0e258ff2e129";

const DEFAULT_PYODIDE_INDEX = [
  "https:",
  "",
  "cdn.jsdelivr.net",
  "pyodide",
  "v0.29.5",
  "full",
  "",
].join("/");

export interface EngineState {
  phase: WorkerPhase;
  detail: string;
  runtimeInfo: RuntimeInfo | null;
  initError: NumerionDiagnosticError | null;
  recoveryCount: number;
}

export interface WorkerLike {
  onmessage: ((event: MessageEvent<Record<string, unknown>>) => void) | null;
  onerror: ((event: { message?: string }) => void) | null;
  postMessage: (msg: unknown) => void;
  terminate: () => void;
}

export interface WorkerManagerOptions {
  createWorker?: () => WorkerLike;
  initTimeoutMs?: number;
  execTimeoutMs?: number;
  getWheelUrl?: () => string;
  getIndexUrl?: () => string;
}

type Listener = (state: EngineState) => void;

interface PendingJob {
  resolve: (res: WorkerResponse<unknown>) => void;
  timer: ReturnType<typeof setTimeout>;
}

export class StructuredWorkerError extends Error {
  readonly diagnostic: NumerionDiagnosticError;

  constructor(diagnostic: NumerionDiagnosticError) {
    super(diagnostic.message);
    this.name = diagnostic.errorType;
    this.diagnostic = diagnostic;
  }
}

function toDiagnosticError(err: unknown, fallbackType = "WorkerInitError"): NumerionDiagnosticError {
  if (err instanceof StructuredWorkerError) {
    return err.diagnostic;
  }
  if (err instanceof Error) {
    return {
      errorType: err.name && err.name !== "Error" ? err.name : fallbackType,
      message: err.message || "Unexpected worker error.",
    };
  }
  return {
    errorType: fallbackType,
    message: String(err),
  };
}

export class NumerionWorkerManager {
  private worker: WorkerLike | null = null;
  private workerGen = 0;
  private initPromise: Promise<RuntimeInfo> | null = null;
  private initReject: ((reason: StructuredWorkerError) => void) | null = null;
  private initTimer: ReturnType<typeof setTimeout> | null = null;
  private pending = new Map<string, PendingJob>();
  private listeners = new Set<Listener>();
  private reqCounter = 0;

  private readonly createWorkerFn: () => WorkerLike;
  private readonly initTimeoutMs: number;
  private readonly execTimeoutMs: number;
  private readonly wheelUrlFn: () => string;
  private readonly indexUrlFn: () => string;

  private state: EngineState = {
    phase: "idle",
    detail: "Python engine idle",
    runtimeInfo: null,
    initError: null,
    recoveryCount: 0,
  };

  constructor(options: WorkerManagerOptions = {}) {
    this.createWorkerFn =
      options.createWorker ??
      (() =>
        new Worker(new URL("../worker/numerion.worker.ts", import.meta.url), {
          type: "module",
        }) as unknown as WorkerLike);
    this.initTimeoutMs = options.initTimeoutMs ?? STUDIO_LIMITS.WORKER_INIT_TIMEOUT_MS;
    this.execTimeoutMs = options.execTimeoutMs ?? STUDIO_LIMITS.WORKER_TIMEOUT_MS;
    this.wheelUrlFn =
      options.getWheelUrl ??
      (() => {
        const base = import.meta.env.BASE_URL || "./";
        return new URL(
          `${base.replace(/\/+$/, "")}/wheels/numerion-0.5.0.dev0-py3-none-any.whl`,
          window.location.href,
        ).href;
      });
    this.indexUrlFn =
      options.getIndexUrl ??
      (() => (import.meta.env.VITE_PYODIDE_INDEX_URL as string | undefined) || DEFAULT_PYODIDE_INDEX);
  }

  getState(): EngineState {
    return this.state;
  }

  subscribe(listener: Listener): () => void {
    this.listeners.add(listener);
    listener(this.state);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(patch: Partial<EngineState>) {
    this.state = { ...this.state, ...patch };
    for (const l of this.listeners) {
      l(this.state);
    }
  }

  private clearInitTracking() {
    if (this.initTimer !== null) {
      clearTimeout(this.initTimer);
      this.initTimer = null;
    }
    this.initPromise = null;
    this.initReject = null;
  }

  private settleAllPending(error: NumerionDiagnosticError) {
    for (const [id, job] of this.pending.entries()) {
      clearTimeout(job.timer);
      job.resolve({
        id,
        ok: false,
        elapsedMs: 0,
        error,
      });
    }
    this.pending.clear();
  }

  private teardownCurrentWorker() {
    this.workerGen += 1;
    if (this.worker) {
      try {
        this.worker.onmessage = null;
        this.worker.onerror = null;
        this.worker.terminate();
      } catch {
        // Ignore terminate errors on already-closed workers
      }
      this.worker = null;
    }
  }

  private handleWorkerFailure(error: NumerionDiagnosticError) {
    const activeReject = this.initReject;
    this.clearInitTracking();
    this.teardownCurrentWorker();
    this.settleAllPending(error);
    this.emit({
      phase: "error",
      detail: error.message,
      runtimeInfo: null,
      initError: error,
    });
    if (activeReject) {
      activeReject(new StructuredWorkerError(error));
    }
  }

  ensureInitialized(): Promise<RuntimeInfo> {
    if (this.state.runtimeInfo && this.worker && this.state.phase !== "error") {
      return Promise.resolve(this.state.runtimeInfo);
    }
    if (this.initPromise) {
      return this.initPromise;
    }

    // Ensure no stale worker lingers from a prior failed state
    this.teardownCurrentWorker();
    const myGen = this.workerGen;

    this.emit({
      phase: "loading-runtime",
      detail: "Starting dedicated NUMERION Web Worker...",
      runtimeInfo: null,
      initError: null,
    });

    let worker: WorkerLike;
    try {
      worker = this.createWorkerFn();
    } catch (err) {
      const diag = toDiagnosticError(err, "WorkerCreationError");
      this.emit({
        phase: "error",
        detail: diag.message,
        runtimeInfo: null,
        initError: diag,
      });
      return Promise.reject(new StructuredWorkerError(diag));
    }
    this.worker = worker;

    const initPromise = new Promise<RuntimeInfo>((resolve, reject) => {
      this.initReject = reject;

      this.initTimer = setTimeout(() => {
        if (myGen !== this.workerGen) return;
        this.handleWorkerFailure({
          errorType: "WorkerInitTimeoutError",
          message: `Python engine initialization timed out after ${Math.round(this.initTimeoutMs / 1000)}s. Verify network access to Pyodide CDN or self-hosted indexUrl and retry.`,
        });
      }, this.initTimeoutMs);

      worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
        if (myGen !== this.workerGen) return;
        const msg = event.data;
        if (msg.type === "progress") {
          this.emit({
            phase: msg.phase as WorkerPhase,
            detail: String(msg.detail ?? ""),
          });
        } else if (msg.type === "ready") {
          const info = msg.info as RuntimeInfo;
          this.clearInitTracking();
          this.emit({
            phase: "ready",
            detail: `Python ${info.pythonVersion} · NumPy ${info.numpyVersion} · NUMERION ${info.numerionVersion}`,
            runtimeInfo: info,
            initError: null,
          });
          resolve(info);
        } else if (msg.type === "init-error") {
          const rawErr = msg.error as NumerionDiagnosticError | undefined;
          this.handleWorkerFailure({
            errorType: rawErr?.errorType || "PyodideInitError",
            message:
              rawErr?.message ||
              "Failed to initialize Pyodide runtime or NUMERION wheel.",
          });
        } else if (msg.type === "result") {
          const id = String(msg.id);
          const job = this.pending.get(id);
          if (job) {
            clearTimeout(job.timer);
            this.pending.delete(id);
            if (this.pending.size === 0 && this.state.runtimeInfo) {
              this.emit({ phase: "ready", detail: `Ready · last run ${msg.elapsedMs} ms` });
            }
            job.resolve({
              id,
              ok: Boolean(msg.ok),
              elapsedMs: Number(msg.elapsedMs ?? 0),
              data: msg.data,
              error: msg.error as NumerionDiagnosticError | undefined,
            });
          }
        }
      };

      worker.onerror = (ev) => {
        if (myGen !== this.workerGen) return;
        this.handleWorkerFailure({
          errorType: "WorkerRuntimeError",
          message: ev.message || "Unexpected Web Worker runtime error.",
        });
      };
    });

    // Cache the promise before posting: a synchronous failure below clears the cache via
    // handleWorkerFailure, and assigning afterwards would re-cache the rejected promise.
    this.initPromise = initPromise;
    try {
      worker.postMessage({
        type: "init",
        wheelUrl: this.wheelUrlFn(),
        indexUrl: this.indexUrlFn(),
        expectedWheelSha256: EXPECTED_WHEEL_SHA256,
      });
    } catch (err) {
      this.handleWorkerFailure(toDiagnosticError(err, "WorkerPostMessageError"));
    }

    return initPromise;
  }

  async run<T>(action: string, payload: unknown): Promise<WorkerResponse<T>> {
    const t0 = performance.now();
    try {
      await this.ensureInitialized();
    } catch (err) {
      return {
        id: "init_failed",
        ok: false,
        elapsedMs: Math.round((performance.now() - t0) * 100) / 100,
        error: toDiagnosticError(err, "WorkerInitError"),
      };
    }

    if (!this.worker) {
      return {
        id: "none",
        ok: false,
        elapsedMs: 0,
        error: { errorType: "WorkerUnavailable", message: "Web Worker is not active." },
      };
    }

    const myGen = this.workerGen;
    const id = `req_${++this.reqCounter}`;
    this.emit({ phase: "busy", detail: `Computing ${action} via NUMERION...` });

    return new Promise<WorkerResponse<T>>((resolve) => {
      const timer = setTimeout(() => {
        if (myGen !== this.workerGen) return;
        this.pending.delete(id);
        this.terminateAndRecover();
        resolve({
          id,
          ok: false,
          elapsedMs: this.execTimeoutMs,
          error: {
            errorType: "ComputationTimeoutError",
            message: `Computation exceeded ${this.execTimeoutMs / 1000}s limit. Worker was terminated and restarted cleanly.`,
          },
        });
      }, this.execTimeoutMs);

      this.pending.set(id, {
        resolve: resolve as (res: WorkerResponse<unknown>) => void,
        timer,
      });

      try {
        this.worker?.postMessage({ type: "exec", id, action, payload });
      } catch (err) {
        clearTimeout(timer);
        this.pending.delete(id);
        const diag = toDiagnosticError(err, "WorkerPostMessageError");
        this.handleWorkerFailure(diag);
        resolve({
          id,
          ok: false,
          elapsedMs: 0,
          error: diag,
        });
      }
    });
  }

  /**
   * Immediately terminates the current worker (cancelling any in-flight initialization
   * or computation) and resets state so the next computation spawns a clean fresh worker.
   */
  terminateAndRecover(): void {
    const activeReject = this.initReject;
    this.clearInitTracking();
    this.teardownCurrentWorker();

    this.settleAllPending({
      errorType: "ComputationCancelled",
      message: "Computation was cancelled by user; worker restarted cleanly.",
    });

    this.emit({
      phase: "idle",
      detail: "Worker terminated and reset cleanly. Ready to re-initialize.",
      runtimeInfo: null,
      initError: null,
      recoveryCount: this.state.recoveryCount + 1,
    });

    if (activeReject) {
      activeReject(
        new StructuredWorkerError({
          errorType: "WorkerInitCancelled",
          message: "Python engine initialization was cancelled; worker reset cleanly.",
        }),
      );
    }
  }
}

export const workerManager = new NumerionWorkerManager();
