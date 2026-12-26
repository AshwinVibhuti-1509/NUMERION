/**
 * Verifies the actual STUDIO_BRIDGE_PYTHON inside Pyodide 0.29.5 against the frozen
 * NUMERION 0.5.0.dev0 wheel for NS-D001, NS-D003, NS-D004, and NS-D005 native fixture parity.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadPyodide } from "pyodide";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const studioRoot = path.resolve(__dirname, "..");
const wheelPath = path.join(studioRoot, "public", "wheels", "numerion-0.5.0.dev0-py3-none-any.whl");
const bridgeTsPath = path.join(studioRoot, "src", "worker", "studioBridgePython.ts");
const fixturePath = path.join(studioRoot, "tests", "fixtures", "native_numerion_reference.json");
const outPath = path.join(studioRoot, "test-results", "bridge_regression_report.json");

function extractBridgePython(tsSource) {
  const startMarker = "export const STUDIO_BRIDGE_PYTHON = `";
  const startIdx = tsSource.indexOf(startMarker);
  assert.ok(startIdx >= 0, "Could not locate STUDIO_BRIDGE_PYTHON start");
  const endIdx = tsSource.lastIndexOf("`;");
  assert.ok(endIdx > startIdx, "Could not locate STUDIO_BRIDGE_PYTHON end");
  return tsSource.slice(startIdx + startMarker.length, endIdx);
}

function assertClose(actual, expected, absTol, relTol, label) {
  const diff = Math.abs(actual - expected);
  const bound = Math.max(absTol, relTol * Math.abs(expected));
  assert.ok(
    diff <= bound,
    `${label}: actual=${actual}, expected=${expected}, diff=${diff} > bound=${bound}`,
  );
}

async function main() {
  const nativeFixture = JSON.parse(fs.readFileSync(fixturePath, "utf-8"));
  const bridgeCode = extractBridgePython(fs.readFileSync(bridgeTsPath, "utf-8"));
  const wheelBytes = fs.readFileSync(wheelPath);

  const pyodide = await loadPyodide();
  await pyodide.loadPackage("numpy");
  pyodide.FS.writeFile("/tmp/numerion.whl", wheelBytes);
  await pyodide.runPythonAsync(`
import site, zipfile
sp = site.getsitepackages()[0]
with zipfile.ZipFile("/tmp/numerion.whl", "r") as zf:
    zf.extractall(sp)
`);
  await pyodide.runPythonAsync(bridgeCode);

  const callBridge = async (action, payload) => {
    pyodide.globals.set("_a", action);
    pyodide.globals.set("_p", JSON.stringify(payload));
    const raw = await pyodide.runPythonAsync("dispatch(_a, _p)");
    return JSON.parse(raw);
  };

  // 1. NS-D005: Compare all 19 entry points field-by-field against native Python fixture
  const v19 = await callBridge("verify_19", {});
  assert.equal(v19.entryPointsVerified, 19);
  const absTol = nativeFixture.tolerances.scalar_abs;
  const relTol = nativeFixture.tolerances.scalar_rel;
  const resTol = nativeFixture.tolerances.residual_abs;
  const comparedFields = [];
  for (const [key, expected] of Object.entries(nativeFixture.results)) {
    const actual = v19.results[key];
    assert.ok(actual !== undefined, `Missing 19-entry-point field: ${key}`);
    if (Array.isArray(expected)) {
      assert.equal(actual.length, expected.length, `Array length mismatch for ${key}`);
      for (let i = 0; i < expected.length; i++) {
        assertClose(actual[i], expected[i], absTol, relTol, `${key}[${i}]`);
      }
    } else {
      const tol = key.includes("residual") || key.includes("backward") ? resTol : absTol;
      assertClose(actual, expected, tol, relTol, key);
    }
    comparedFields.push(key);
  }

  // 2. NS-D001: Root trace step_or_enclosure + bisection bracket diagnostics + custom Newton FD evals
  const rootsPreset = await callBridge("roots", {
    presetId: "sqrt2",
    a: 1,
    b: 2,
    x0: 1.5,
    x1: 2.0,
    atol: 1e-10,
    rtol: 1e-10,
    maxIter: 60,
  });
  const mBis = rootsPreset.methods.find((m) => m.method === "bisect");
  const mNew = rootsPreset.methods.find((m) => m.method === "newton");
  const mSec = rootsPreset.methods.find((m) => m.method === "secant");
  assert.ok(mBis.ok && mBis.converged);
  assert.ok(Array.isArray(mBis.bracket) && mBis.bracket.length === 2);
  assert.ok(typeof mBis.bracket_half_width === "number" && mBis.bracket_half_width > 0);
  assert.ok(typeof mBis.candidate_enclosure === "number" && mBis.candidate_enclosure > 0);
  assert.ok(mBis.trace.some((r) => typeof r.step_or_enclosure === "number" && r.step_or_enclosure > 0));
  assert.ok(mNew.trace.some((r) => typeof r.step_or_enclosure === "number" && r.step_or_enclosure > 0));
  assert.ok(mSec.trace.some((r) => typeof r.step_or_enclosure === "number" && r.step_or_enclosure > 0));
  assert.equal(mNew.derivative_approximated, false);
  assert.equal(mNew.derivative_approx_f_evals, 0);

  const rootsCustomFd = await callBridge("roots", {
    presetId: "custom",
    expression: "x**2 - 2",
    derivativeExpression: "",
    a: 1,
    b: 2,
    x0: 1.5,
    x1: 2.0,
    atol: 1e-10,
    rtol: 1e-10,
    maxIter: 60,
  });
  const mNewFd = rootsCustomFd.methods.find((m) => m.method === "newton");
  assert.equal(mNewFd.derivative_approximated, true);
  assert.equal(mNewFd.derivative_approx_f_evals, 2 * mNewFd.derivative_evaluations);
  assert.ok(mNewFd.function_evaluations > 0);

  // 3. NS-D004: ODE Harmonic Oscillator 2D vector errors vs native fixture
  const odeHo = await callBridge("ode", {
    presetId: "harmonic",
    tEnd: 6.283185,
    nSteps: 60,
    paramA: 1.0,
  });
  const hoRk4 = odeHo.solvers.find((s) => s.method === "rk4");
  const refHo = nativeFixture.harmonic_rk4_vector_reference;
  assert.ok(hoRk4.success);
  assertClose(hoRk4.end_l2_error, refHo.end_l2_error, 1e-12, 1e-11, "ho_rk4.end_l2_error");
  assertClose(hoRk4.max_l2_error, refHo.max_l2_error, 1e-12, 1e-11, "ho_rk4.max_l2_error");
  assertClose(hoRk4.end_linf_error, refHo.end_linf_error, 1e-12, 1e-11, "ho_rk4.end_linf_error");
  assertClose(hoRk4.max_linf_error, refHo.max_linf_error, 1e-12, 1e-11, "ho_rk4.max_linf_error");
  assert.equal(hoRk4.per_component_max_errors.length, 2);
  // Confirm vector L2 norm strictly exceeds position-only error on harmonic oscillator
  assert.ok(hoRk4.end_l2_error > hoRk4.per_component_end_errors[0]);

  // 4. NS-D003: All 5 required supervisor RC reproductions
  const rc1 = await callBridge("applied_rc", { R: 100, C: 0.001, V0: 5, tEnd: 5.0, vThreshold: 1 });
  assert.equal(rc1.thresholdStatus, "ok");
  assert.ok(rc1.tStarExact !== null && rc1.tStarInterpBisect !== null && rc1.thresholdInterpError !== null);
  assert.ok(rc1.solvers.rk4.stable && rc1.solvers.rk4.success);

  // Observed RC orders must be reported as empirical refinement measurements, not convergence proofs
  const rcDefault = await callBridge("applied_rc", { R: 1000, C: 0.001, V0: 5, tEnd: 5.0, vThreshold: 1 });
  for (const nm of ["euler", "rk2", "rk4"]) {
    assert.ok(rcDefault.orders[nm].length > 0, `${nm}: expected observed orders`);
    assert.match(rcDefault.orderStatus[nm], /Empirical refinement measurement.*not proof of asymptotic convergence/);
  }

  const rc2 = await callBridge("applied_rc", { R: 10, C: 0.0001, V0: 5, tEnd: 5.0, vThreshold: 1 });
  assert.equal(rc2.thresholdStatus, "trajectory_unstable_or_unresolved");
  assert.equal(rc2.tStarInterpBisect, null);
  assert.equal(rc2.orders.euler.length, 0);
  assert.equal(rc2.orders.rk4.length, 0);

  let rcZeroRejected = false;
  try {
    await callBridge("applied_rc", { R: 0, C: 0.001, V0: 5, tEnd: 5.0, vThreshold: 1 });
  } catch (err) {
    rcZeroRejected = String(err).includes("NumerionValidationError");
  }
  assert.equal(rcZeroRejected, true, "Zero resistance R=0 must raise NumerionValidationError");

  const rcOutside = await callBridge("applied_rc", { R: 10000, C: 0.001, V0: 5, tEnd: 5.0, vThreshold: 1 });
  assert.equal(rcOutside.thresholdStatus, "outside_simulated_interval");
  assert.equal(rcOutside.tStarInterpBisect, null);

  const report = {
    status: "PASS",
    pyodide_version: pyodide.version,
    native_fixture_fields_compared: comparedFields.length,
    ns_d001_root_trace_verified: true,
    ns_d001_newton_fd_eval_separation_verified: true,
    ns_d003_rc_reproductions_verified: {
      r100_c0p001: rc1.thresholdStatus,
      r10_c0p0001_stiff_unstable: rc2.thresholdStatus,
      zero_input_rejected: rcZeroRejected,
      threshold_outside_interval: rcOutside.thresholdStatus,
    },
    ns_d004_harmonic_vector_l2_verified: true,
  };
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n", "utf-8");
  console.log(JSON.stringify(report, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
