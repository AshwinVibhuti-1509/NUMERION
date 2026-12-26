/**
 * Explicit resource limits enforced on both client validation and the Pyodide worker bridge.
 * Prevents runaway browser computations while allowing authentic scientific experiments.
 */
export const STUDIO_LIMITS = {
  ROOT_MAX_ITER_MIN: 1,
  ROOT_MAX_ITER_MAX: 500,
  ROOT_TOL_MIN: 1e-15,
  ROOT_TOL_MAX: 1e-1,

  QUAD_SUBINTERVALS_MIN: 2,
  QUAD_SUBINTERVALS_MAX: 4000,

  LINALG_DIM_MIN: 2,
  LINALG_DIM_MAX: 8,
  LINALG_API_DIM_MAX: 12,

  INTERP_NODES_MIN: 2,
  INTERP_NODES_MAX: 35,

  ODE_STEPS_MIN: 1,
  ODE_STEPS_MAX: 4000,

  EXPR_MAX_LENGTH: 120,
  WORKER_INIT_TIMEOUT_MS: 90_000,
  WORKER_TIMEOUT_MS: 30_000,
} as const;

export const ALLOWED_MATH_FUNCTIONS = new Set([
  "sin",
  "cos",
  "tan",
  "exp",
  "log",
  "sqrt",
  "abs",
  "cosh",
  "sinh",
  "tanh",
  "atan",
]);

export const ALLOWED_MATH_CONSTANTS = new Set(["pi", "e", "x"]);
