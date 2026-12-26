import { describe, expect, it } from "vitest";
import type { RuntimeInfo } from "../../src/engine/types";
import { NumerionWorkerManager, type WorkerLike } from "../../src/engine/workerManager";

const MOCK_INFO: RuntimeInfo = {
  pyodideVersion: "0.29.5",
  pythonVersion: "3.13.2",
  numpyVersion: "2.2.5",
  numerionVersion: "0.5.0.dev0",
  wheelSha256: "c1227fbed0409d9720c6b1026bb27ae6270669e7d4c83328128c0e258ff2e129",
  compatibilitySatisfied: true,
  indexUrl: "https://example.invalid/pyodide/",
};

class MockWorker implements WorkerLike {
  onmessage: ((event: MessageEvent<Record<string, unknown>>) => void) | null = null;
  onerror: ((event: { message?: string }) => void) | null = null;
  terminated = false;
  posted: unknown[] = [];

  postMessage(msg: unknown): void {
    this.posted.push(msg);
  }

  terminate(): void {
    this.terminated = true;
  }

  emitMessage(data: Record<string, unknown>): void {
    this.onmessage?.({ data } as MessageEvent<Record<string, unknown>>);
  }

  emitError(message: string): void {
    this.onerror?.({ message });
  }
}

describe("NumerionWorkerManager lifecycle reliability (NS-D002)", () => {
  it("turns CDN initialization failure into structured error, releases resources, and allows clean retry", async () => {
    const workers: MockWorker[] = [];
    const mgr = new NumerionWorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      initTimeoutMs: 500,
      execTimeoutMs: 500,
      getWheelUrl: () => "http://localhost/wheels/numerion.whl",
      getIndexUrl: () => "https://cdn.example/pyodide/",
    });

    // First run fails during CDN init
    const p1 = mgr.run("roots", { presetId: "sqrt2" });
    expect(workers.length).toBe(1);
    workers[0].emitMessage({
      type: "init-error",
      error: { errorType: "PyodideCdnInitError", message: "Failed to fetch pyodide.mjs" },
    });

    const res1 = await p1;
    expect(res1.ok).toBe(false);
    expect(res1.error?.errorType).toBe("PyodideCdnInitError");
    expect(workers[0].terminated).toBe(true);
    expect(mgr.getState().phase).toBe("error");

    // Retry spawns a fresh worker and succeeds
    const p2 = mgr.run<{ okValue: number }>("roots", { presetId: "sqrt2" });
    expect(workers.length).toBe(2);
    workers[1].emitMessage({ type: "ready", info: MOCK_INFO });
    await Promise.resolve();
    const execMsg = workers[1].posted.find((m) => (m as { type?: string }).type === "exec") as { id: string };
    expect(execMsg).toBeDefined();

    // Stale message from failed worker[0] must be ignored
    workers[0].emitMessage({ type: "result", id: execMsg.id, ok: true, elapsedMs: 1, data: { okValue: 999 } });

    workers[1].emitMessage({ type: "result", id: execMsg.id, ok: true, elapsedMs: 12, data: { okValue: 42 } });
    const res2 = await p2;
    expect(res2.ok).toBe(true);
    expect(res2.data?.okValue).toBe(42);
  });

  it("enforces finite initialization timeout and settles waiting callers", async () => {
    const workers: MockWorker[] = [];
    const mgr = new NumerionWorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      initTimeoutMs: 40,
      execTimeoutMs: 200,
      getWheelUrl: () => "http://localhost/wheels/numerion.whl",
      getIndexUrl: () => "https://cdn.example/pyodide/",
    });

    const res = await mgr.run("roots", {});
    expect(res.ok).toBe(false);
    expect(res.error?.errorType).toBe("WorkerInitTimeoutError");
    expect(workers[0].terminated).toBe(true);
    expect(mgr.getState().phase).toBe("error");
  });

  it("settles waiting callers when cancelled during initialization and recovers for next run", async () => {
    const workers: MockWorker[] = [];
    const mgr = new NumerionWorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      initTimeoutMs: 500,
      execTimeoutMs: 500,
      getWheelUrl: () => "http://localhost/wheels/numerion.whl",
      getIndexUrl: () => "https://cdn.example/pyodide/",
    });

    const pInit = mgr.run("ode", {});
    expect(workers.length).toBe(1);
    mgr.terminateAndRecover();

    const resCancelled = await pInit;
    expect(resCancelled.ok).toBe(false);
    expect(resCancelled.error?.errorType).toBe("WorkerInitCancelled");
    expect(workers[0].terminated).toBe(true);
    expect(mgr.getState().phase).toBe("idle");

    // Fresh run succeeds after recovery
    const pNext = mgr.run<{ recovered: boolean }>("ode", {});
    expect(workers.length).toBe(2);
    workers[1].emitMessage({ type: "ready", info: MOCK_INFO });
    await Promise.resolve();
    const execMsg = workers[1].posted.find((m) => (m as { type?: string }).type === "exec") as { id: string };
    workers[1].emitMessage({ type: "result", id: execMsg.id, ok: true, elapsedMs: 5, data: { recovered: true } });

    const resNext = await pNext;
    expect(resNext.ok).toBe(true);
    expect(resNext.data?.recovered).toBe(true);
  });

  it("settles all pending computations when worker crashes or is terminated mid-execution", async () => {
    const workers: MockWorker[] = [];
    const mgr = new NumerionWorkerManager({
      createWorker: () => {
        const w = new MockWorker();
        workers.push(w);
        return w;
      },
      initTimeoutMs: 500,
      execTimeoutMs: 500,
      getWheelUrl: () => "http://localhost/wheels/numerion.whl",
      getIndexUrl: () => "https://cdn.example/pyodide/",
    });

    const initP = mgr.ensureInitialized();
    workers[0].emitMessage({ type: "ready", info: MOCK_INFO });
    await initP;

    const jobA = mgr.run("roots", {});
    const jobB = mgr.run("ode", {});
    await Promise.resolve();
    workers[0].emitError("Simulated worker crash");

    const [resA, resB] = await Promise.all([jobA, jobB]);
    expect(resA.ok).toBe(false);
    expect(resA.error?.errorType).toBe("WorkerRuntimeError");
    expect(resB.ok).toBe(false);
    expect(resB.error?.errorType).toBe("WorkerRuntimeError");
    expect(workers[0].terminated).toBe(true);
  });
});

describe("NumerionWorkerManager synchronous init postMessage failure recovery", () => {
  class ThrowingInitWorker extends MockWorker {
    override postMessage(msg: unknown): void {
      if ((msg as { type?: string }).type === "init") {
        throw new Error("Simulated synchronous postMessage failure");
      }
      super.postMessage(msg);
    }
  }

  function managerFailingFirst(failures: number) {
    const workers: MockWorker[] = [];
    const mgr = new NumerionWorkerManager({
      createWorker: () => {
        const w = workers.length < failures ? new ThrowingInitWorker() : new MockWorker();
        workers.push(w);
        return w;
      },
      initTimeoutMs: 500,
      execTimeoutMs: 500,
      getWheelUrl: () => "http://localhost/wheels/numerion.whl",
      getIndexUrl: () => "https://cdn.example/pyodide/",
    });
    return { mgr, workers };
  }

  it("does not cache the rejected init promise and spawns a fresh worker on retry", async () => {
    const { mgr, workers } = managerFailingFirst(2);

    // Two consecutive failures must each reach a newly created worker
    for (let attempt = 1; attempt <= 2; attempt++) {
      const res = await mgr.run("roots", {});
      expect(res.ok).toBe(false);
      expect(res.error?.errorType).toBe("WorkerPostMessageError");
      expect(workers.length).toBe(attempt);
      expect(workers[attempt - 1].terminated).toBe(true);
      expect(mgr.getState().phase).toBe("error");
    }

    // Third attempt recovers without an explicit terminateAndRecover()
    const pending = mgr.run<{ recovered: boolean }>("roots", {});
    expect(workers.length).toBe(3);
    workers[2].emitMessage({ type: "ready", info: MOCK_INFO });
    await Promise.resolve();
    const execMsg = workers[2].posted.find((m) => (m as { type?: string }).type === "exec") as { id: string };
    expect(execMsg).toBeDefined();
    workers[2].emitMessage({ type: "result", id: execMsg.id, ok: true, elapsedMs: 3, data: { recovered: true } });

    const res = await pending;
    expect(res.ok).toBe(true);
    expect(res.data?.recovered).toBe(true);
    expect(mgr.getState().phase).toBe("ready");
    expect(mgr.getState().initError).toBeNull();
  });

  it("rejects the failing caller but preserves a retry started from a state listener", async () => {
    const { mgr, workers } = managerFailingFirst(1);
    let retry: Promise<RuntimeInfo> | null = null;
    mgr.subscribe((state) => {
      if (state.phase === "error" && !retry) {
        retry = mgr.ensureInitialized();
      }
    });

    await expect(mgr.ensureInitialized()).rejects.toThrow("Simulated synchronous postMessage failure");
    expect(workers.length).toBe(2);
    expect(workers[1].terminated).toBe(false);
    expect(mgr.ensureInitialized()).toBe(retry);

    workers[1].emitMessage({ type: "ready", info: MOCK_INFO });
    await expect(retry).resolves.toEqual(MOCK_INFO);
  });
});
