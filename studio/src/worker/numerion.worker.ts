/// <reference lib="webworker" />
import { STUDIO_BRIDGE_PYTHON } from "./studioBridgePython";

interface InitMsg {
  type: "init";
  wheelUrl: string;
  indexUrl: string;
  expectedWheelSha256: string;
}

interface ExecMsg {
  type: "exec";
  id: string;
  action: string;
  payload: unknown;
}

type IncomingMsg = InitMsg | ExecMsg;

interface PyodideInstance {
  version: string;
  loadPackage: (pkgs: string | string[]) => Promise<void>;
  runPythonAsync: (code: string) => Promise<unknown>;
  FS: { writeFile: (path: string, data: Uint8Array) => void };
  globals: {
    get: (name: string) => unknown;
    set: (name: string, val: unknown) => void;
  };
}

let pyodide: PyodideInstance | null = null;
let ready = false;

async function sha256Hex(buffer: ArrayBuffer): Promise<string> {
  const hash = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(hash))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function postProgress(phase: string, detail: string) {
  self.postMessage({ type: "progress", phase, detail });
}

async function handleInit(msg: InitMsg) {
  try {
    postProgress("loading-runtime", "Loading Pyodide 0.29.5 WebAssembly runtime...");
    const pyodideModuleUrl = `${msg.indexUrl.replace(/\/+$/, "")}/pyodide.mjs`;
    const mod = (await import(/* @vite-ignore */ pyodideModuleUrl)) as {
      loadPyodide: (opts: { indexURL: string }) => Promise<PyodideInstance>;
    };
    pyodide = await mod.loadPyodide({ indexURL: msg.indexUrl });

    postProgress("loading-numpy", "Loading NumPy 2.x into Pyodide...");
    await pyodide.loadPackage("numpy");

    postProgress("loading-wheel", "Fetching & verifying NUMERION 0.5.0.dev0 wheel...");
    const resp = await fetch(msg.wheelUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch NUMERION wheel (${resp.status}) from ${msg.wheelUrl}`);
    }
    const buf = await resp.arrayBuffer();
    const actualSha = await sha256Hex(buf);
    if (msg.expectedWheelSha256 && actualSha !== msg.expectedWheelSha256) {
      throw new Error(
        `Wheel SHA-256 mismatch: expected ${msg.expectedWheelSha256}, got ${actualSha}`,
      );
    }

    pyodide.FS.writeFile("/tmp/numerion.whl", new Uint8Array(buf));
    const infoJson = (await pyodide.runPythonAsync(`
import json, site, sys, zipfile
import numpy as np

sp = site.getsitepackages()[0]
with zipfile.ZipFile("/tmp/numerion.whl", "r") as zf:
    zf.extractall(sp)

import numerion
py_ver = ".".join(map(str, sys.version_info[:3]))
np_ver = np.__version__
np_parts = tuple(int(x) for x in np_ver.split(".")[:2])
compat_ok = (sys.version_info >= (3, 12)) and ((2, 1) <= np_parts < (3, 0))
if not compat_ok:
    raise RuntimeError(f"Incompatible runtime: Python {py_ver}, NumPy {np_ver}")

json.dumps({
    "pythonVersion": py_ver,
    "numpyVersion": np_ver,
    "numerionVersion": numerion.__version__,
    "compatibilitySatisfied": compat_ok,
})
`)) as string;

    await pyodide.runPythonAsync(STUDIO_BRIDGE_PYTHON);
    const info = JSON.parse(infoJson) as Record<string, unknown>;
    ready = true;
    self.postMessage({
      type: "ready",
      info: {
        ...info,
        pyodideVersion: pyodide.version,
        wheelSha256: actualSha,
        indexUrl: msg.indexUrl,
      },
    });
  } catch (err) {
    ready = false;
    const rawMsg = err instanceof Error ? err.message : String(err);
    const isCdnOrFetch =
      /failed to fetch|network|import|pyodide\.mjs|loadpackage/i.test(rawMsg);
    self.postMessage({
      type: "init-error",
      error: {
        errorType: isCdnOrFetch
          ? "PyodideCdnInitError"
          : err instanceof Error && err.name && err.name !== "Error"
            ? err.name
            : "PyodideInitError",
        message: rawMsg,
      },
    });
  }
}

async function handleExec(msg: ExecMsg) {
  const t0 = performance.now();
  if (!ready || !pyodide) {
    self.postMessage({
      type: "result",
      id: msg.id,
      ok: false,
      elapsedMs: 0,
      error: {
        errorType: "WorkerNotReadyError",
        message: "NUMERION Python Web Worker is not initialized.",
      },
    });
    return;
  }
  try {
    pyodide.globals.set("_studio_action", msg.action);
    pyodide.globals.set("_studio_payload", JSON.stringify(msg.payload ?? {}));
    const raw = (await pyodide.runPythonAsync(
      "dispatch(_studio_action, _studio_payload)",
    )) as string;
    const data = JSON.parse(raw);
    self.postMessage({
      type: "result",
      id: msg.id,
      ok: true,
      elapsedMs: Math.round((performance.now() - t0) * 100) / 100,
      data,
    });
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : String(err);
    const lines = rawMsg.trim().split("\n");
    const lastLine = lines[lines.length - 1] || rawMsg;
    const colonIdx = lastLine.indexOf(":");
    const errorType = colonIdx > 0 ? lastLine.slice(0, colonIdx).trim() : "PythonError";
    const cleanMsg = colonIdx > 0 ? lastLine.slice(colonIdx + 1).trim() : lastLine;
    self.postMessage({
      type: "result",
      id: msg.id,
      ok: false,
      elapsedMs: Math.round((performance.now() - t0) * 100) / 100,
      error: {
        errorType,
        message: cleanMsg,
      },
    });
  }
}

self.onmessage = (event: MessageEvent<IncomingMsg>) => {
  const msg = event.data;
  if (msg.type === "init") {
    void handleInit(msg);
  } else if (msg.type === "exec") {
    void handleExec(msg);
  }
};
