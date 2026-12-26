import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { loadPyodide } from "pyodide";

const wheelPath = path.resolve("public/wheels/numerion-0.5.0.dev0-py3-none-any.whl");
const wheelBytes = fs.readFileSync(wheelPath);
const wheelSha = crypto.createHash("sha256").update(wheelBytes).digest("hex");

const pyodide = await loadPyodide();
await pyodide.loadPackage("numpy");

pyodide.FS.writeFile("/tmp/numerion.whl", new Uint8Array(wheelBytes));
const reportJson = await pyodide.runPythonAsync(`
import json, math, sys, site, zipfile
import numpy as np

sp = site.getsitepackages()[0]
with zipfile.ZipFile("/tmp/numerion.whl", "r") as zf:
    zf.extractall(sp)

import numerion
from numerion import (
    BarycentricInterpolator,
    absolute_error,
    backward_substitute,
    bisect,
    estimate_convergence_order,
    euler,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
    newton,
    normalized_backward_error,
    relative_error,
    residual,
    rk2,
    rk4,
    secant,
    simpson,
    trapezoidal,
)

py_ver = ".".join(map(str, sys.version_info[:3]))
np_ver = np.__version__
np_parts = tuple(int(x) for x in np_ver.split(".")[:2])
compat_ok = (sys.version_info >= (3, 12)) and ((2, 1) <= np_parts < (3, 0))

# Exercise all 19 public numerical entry points
r_bis = bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12)
r_new = newton(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5, atol=1e-12, rtol=1e-12)
r_sec = secant(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12)
q_trap = trapezoidal(math.sin, 0.0, math.pi, 200)
q_simp = simpson(math.sin, 0.0, math.pi, 200)

A = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
b = np.array([5.0, 6.0, 5.0])
fac = lu_factor(A)
y_fwd = forward_substitute(fac.L, b[fac.pivots])
x_bwd = backward_substitute(fac.U, y_fwd)
ls_lu = lu_solve(fac, b, A=A)
ls_gs = gaussian_solve(A, b)

interp = BarycentricInterpolator(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.25, 1.0]))
interp_val = float(interp(0.75))

ode_e = euler(lambda t, y: -y, (0.0, 1.0), 1.0, 100)
ode_2 = rk2(lambda t, y: -y, (0.0, 1.0), 1.0, 100)
ode_4 = rk4(lambda t, y: -y, (0.0, 1.0), 1.0, 100)

ae = float(absolute_error(r_bis.root, math.sqrt(2.0)))
re = float(relative_error(r_bis.root, math.sqrt(2.0)))
ord_est = [float(v) for v in estimate_convergence_order([0.1, 0.05, 0.025], [1e-2, 2.5e-3, 6.25e-4])]
res_v = [float(v) for v in residual(A, ls_gs.solution, b)]
bwd_e = float(normalized_backward_error(A, ls_gs.solution, b))

out = {
    "pyodide_version": pyodide_ver if "pyodide_ver" in globals() else "0.29.5",
    "python_version": py_ver,
    "numpy_version": np_ver,
    "numerion_version": numerion.__version__,
    "compatibility_satisfied": compat_ok,
    "entry_points_verified": 19,
    "results": {
        "bisect_root": float(r_bis.root),
        "newton_root": float(r_new.root),
        "secant_root": float(r_sec.root),
        "trapezoidal_sin": float(q_trap.value),
        "simpson_sin": float(q_simp.value),
        "lu_solution": [float(v) for v in ls_lu.solution],
        "gaussian_solution": [float(v) for v in ls_gs.solution],
        "forward_backward_solution": [float(v) for v in x_bwd],
        "barycentric_0p75": interp_val,
        "euler_end": float(ode_e.y[-1]),
        "rk2_end": float(ode_2.y[-1]),
        "rk4_end": float(ode_4.y[-1]),
        "absolute_error": ae,
        "relative_error": re,
        "convergence_order": ord_est,
        "residual_max": max(abs(v) for v in res_v),
        "normalized_backward_error": bwd_e,
    },
}
json.dumps(out, indent=2)
`);

const parsed = JSON.parse(reportJson);
parsed.wheel_sha256 = wheelSha;
parsed.pyodide_version = pyodide.version;
fs.mkdirSync("test-results", { recursive: true });
fs.writeFileSync("test-results/pyodide_compat_report.json", JSON.stringify(parsed, null, 2));
console.log(JSON.stringify(parsed, null, 2));
if (!parsed.compatibility_satisfied) {
  process.exit(1);
}
