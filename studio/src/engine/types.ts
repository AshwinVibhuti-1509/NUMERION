export type ThemeMode = "dark" | "light";

export type NavSection =
  | "home"
  | "labs"
  | "applied"
  | "academy"
  | "benchmarks"
  | "docs"
  | "about";

export type LabId =
  | "roots"
  | "integration"
  | "linalg"
  | "interpolation"
  | "ode"
  | "stability";

export type WorkerPhase =
  | "idle"
  | "loading-runtime"
  | "loading-numpy"
  | "loading-wheel"
  | "ready"
  | "busy"
  | "error";

export interface RuntimeInfo {
  pyodideVersion: string;
  pythonVersion: string;
  numpyVersion: string;
  numerionVersion: string;
  wheelSha256: string;
  compatibilitySatisfied: boolean;
  indexUrl: string;
}

export interface NumerionDiagnosticError {
  errorType: string;
  message: string;
  module?: string;
  partialData?: Record<string, unknown>;
}

export interface WorkerResponse<T = unknown> {
  id: string;
  ok: boolean;
  elapsedMs: number;
  data?: T;
  error?: NumerionDiagnosticError;
}

export interface RootTraceRow {
  iteration: number;
  x: number;
  fx: number;
  step_or_enclosure: number | null;
  diagnostic_kind: "candidate_enclosure" | "step_size";
}

export interface RootMethodOutput {
  method: "bisect" | "newton" | "secant";
  ok: boolean;
  root: number | null;
  converged: boolean;
  termination_reason: string;
  iterations: number;
  function_evaluations: number;
  derivative_evaluations: number;
  derivative_approximated: boolean;
  derivative_approx_f_evals: number;
  residual: number | null;
  bracket: [number, number] | null;
  bracket_half_width: number | null;
  candidate_enclosure: number | null;
  last_step: number | null;
  trace: RootTraceRow[];
  error?: NumerionDiagnosticError;
}

export interface RootLabResult {
  presetId: string;
  expression: string;
  xGrid: number[];
  yGrid: number[];
  methods: RootMethodOutput[];
}

export interface IntegrationMethodOutput {
  method: "trapezoidal" | "simpson";
  ok: boolean;
  value: number | null;
  subintervals: number;
  evaluations: number;
  abs_error: number | null;
  rel_error: number | null;
  error?: NumerionDiagnosticError;
}

export interface IntegrationRefinementRow {
  n: number;
  h: number;
  trap_err: number | null;
  simp_err: number | null;
}

export interface IntegrationLabResult {
  presetId: string;
  expression: string;
  a: number;
  b: number;
  n: number;
  exactValue: number | null;
  xFine: number[];
  yFine: number[];
  xNodes: number[];
  yNodes: number[];
  methods: IntegrationMethodOutput[];
  refinement: IntegrationRefinementRow[];
  trapOrder: number[];
  simpOrder: number[];
}

export interface LinearAlgebraLabResult {
  n: number;
  A: number[][];
  b: number[];
  luOk: boolean;
  luError?: NumerionDiagnosticError;
  pivots?: number[];
  L?: number[][];
  U?: number[][];
  swapCount?: number;
  matrixInfNorm?: number;
  minAbsPivot?: number;
  nearSingular?: boolean;
  luSolution?: number[];
  gaussianSolution?: number[];
  forwardY?: number[];
  backwardX?: number[];
  residualVec?: number[];
  residualInfNorm?: number;
  normalizedBackwardError?: number;
  condEstimate?: number | null;
  multiRhsDemo?: Array<{
    label: string;
    rhs: number[];
    solution: number[];
    residualInfNorm: number;
    normalizedBackwardError: number;
  }>;
}

export interface InterpolationLabResult {
  presetId: string;
  nodesX: number[];
  nodesY: number[];
  xEval: number[];
  yInterp: number[];
  yRef: number[] | null;
  absError: number[] | null;
  maxError: number | null;
  chebyshevComparison?: {
    nodesX: number[];
    nodesY: number[];
    yInterp: number[];
    absError: number[] | null;
    maxError: number | null;
  };
  extrapolationTest: {
    queryX: number;
    rejected: boolean;
    errorType: string;
    message: string;
  };
}

export interface ODESeriesOutput {
  method: "euler" | "rk2" | "rk4";
  success: boolean;
  termination_reason: string;
  t: number[];
  y: number[][];
  steps_taken: number;
  steps_requested: number;
  function_evaluations: number;
  end_l2_error: number | null;
  max_l2_error: number | null;
  end_linf_error: number | null;
  max_linf_error: number | null;
  per_component_end_errors: number[] | null;
  per_component_max_errors: number[] | null;
  message: string;
}

export interface ODELabResult {
  presetId: string;
  dimension: number;
  stateLabels: string[];
  t0: number;
  tEnd: number;
  nSteps: number;
  h: number;
  exactT: number[] | null;
  exactY: number[][] | null;
  solvers: ODESeriesOutput[];
}

export interface StabilityLabResult {
  lambdaReal: number;
  lambdaImag: number;
  h: number;
  zReal: number;
  zImag: number;
  nSteps: number;
  amplificationFactors: {
    euler: number;
    rk2: number;
    rk4: number;
  };
  gridReal: number[];
  gridImag: number[];
  magEuler: number[][];
  magRk2: number[][];
  magRk4: number[][];
  exactRealBounds: {
    euler: number;
    rk2: number;
    rk4: number;
  };
  dahlquist: {
    t: number[];
    exact: number[];
    euler: number[];
    rk2: number[];
    rk4: number[];
    eulerSuccess: boolean;
    rk2Success: boolean;
    rk4Success: boolean;
  };
}

export interface AppliedRCSolverTrace {
  t: number[];
  v: Array<number | null>;
  success: boolean;
  stable: boolean;
  stabilityRatio: number;
  stepsTaken: number;
  stepsRequested: number;
  terminationReason: string;
  functionEvaluations: number;
}

export interface AppliedRCResult {
  R: number;
  C: number;
  tau: number;
  V0: number;
  tEnd: number;
  vThreshold: number;
  tExact: number[];
  vExact: number[];
  solvers: {
    euler: AppliedRCSolverTrace;
    rk2: AppliedRCSolverTrace;
    rk4: AppliedRCSolverTrace;
  };
  orders: {
    euler: Array<number | null>;
    rk2: Array<number | null>;
    rk4: Array<number | null>;
  };
  orderStatus: {
    euler: string;
    rk2: string;
    rk4: string;
  };
  tStarExact: number | null;
  tStarAnalyticalBisect: number | null;
  tStarInterpBisect: number | null;
  thresholdInterpError: number | null;
  thresholdStatus:
    | "ok"
    | "threshold_above_v0"
    | "outside_simulated_interval"
    | "trajectory_unstable_or_unresolved";
  thresholdNote: string;
  deltaEExact: number;
  energyTrap: number;
  energySimp: number;
  energyErrTrap: number;
  energyErrSimp: number;
}

export interface AppliedSensorResult {
  nNodes: number;
  vObs: number;
  deltaV: number;
  noiseSigma: number;
  tEval: number[];
  vTrue: number[];
  vEq: number[];
  vCh: number[];
  vNoisyEq: number[];
  vNoisyCh: number[];
  maxErrEq: number;
  maxErrCh: number;
  maxErrNoisyEq: number;
  maxErrNoisyCh: number;
  tExact: number;
  tInverted: number;
  invErr: number;
  dtObserved: number;
  dtFirstOrder: number;
  extrapolationError: { errorType: string; message: string };
}

export interface AppliedThermalResult {
  tAmbient: number;
  gFinAmbient: number;
  qDie: number;
  qSpreader: number;
  nodeNames: string[];
  steadyNominal: number[];
  steadyDegraded: number[];
  dieTempRiseDegraded: number;
  scenarios: Array<{
    name: string;
    q: number[];
    temps: number[];
    residualMax: number;
    normalizedBackwardError: number;
  }>;
  heatInputW: number;
  heatRejectedW: number;
  transientT: number[];
  transientY: number[][];
  rk4Evals: number;
  rk4Success: boolean;
}

export interface EntryPointParityReport {
  pyodideVersion: string;
  pythonVersion: string;
  numpyVersion: string;
  numerionVersion: string;
  entryPointsVerified: number;
  results: Record<string, unknown>;
}
