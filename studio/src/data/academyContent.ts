export interface AcademyModule {
  id: string;
  milestone: string;
  title: string;
  sourceModule: string;
  formulaTex: string;
  derivation: string;
  pseudocode: string;
  complexity: string;
  workedExample: string;
  failureInvestigation: string;
  exercisePrompt: string;
  exerciseHint: string;
}

export const ACADEMY_MODULES: AcademyModule[] = [
  {
    id: "roots",
    milestone: "M01",
    title: "Scalar Root Finding — Bisection, Newton & Secant",
    sourceModule: "src/numerion/roots.py",
    formulaTex: "x_{k+1} = x_k - \\frac{f(x_k)}{f'(x_k)}, \\quad x_{k+1} = x_k - f(x_k)\\frac{x_k - x_{k-1}}{f(x_k)-f(x_{k-1})}",
    derivation:
      "Bisection halves a sign-changing bracket [a, b] guaranteed by the Intermediate Value Theorem, yielding linear convergence (rate 1/2). Newton's method applies a first-order Taylor linearization around x_k, achieving local quadratic convergence when f'(x*) ≠ 0. Secant replaces f'(x_k) with a backward finite difference, achieving superlinear order φ ≈ 1.618 without derivative evaluations.",
    pseudocode: `function BISECT(f, a, b, atol, rtol, max_iter):
  require f(a) * f(b) <= 0
  for k = 1 .. max_iter:
    m = a + (b - a) / 2   # overflow-safe midpoint
    if |f(m)| == 0 or max(|m-a|, |b-m|) <= atol + rtol*|m|:
      return m
    if sign(f(a)) * sign(f(m)) < 0: b = m else: a = m`,
    complexity:
      "Bisection: O(log₂((b−a)/tol)) evaluations (guaranteed). Newton: O(log log(1/tol)) near simple roots, 1 f + 1 f' per step. Secant: ~1.44× Newton iterations, 1 f per step.",
    workedExample:
      "Solving f(x) = x² − 2 on [1, 2] to 10⁻¹⁰: Bisection takes 34 iterations (36 fevals); Newton from x₀ = 1.5 takes 4 iterations (5 fevals, 4 devals); Secant from (1, 2) takes 6 iterations (8 fevals).",
    failureInvestigation:
      "Multiple roots (e.g., f(x) = (x − 1)²) degrade Newton from quadratic to linear convergence, while zero-derivative stationary points return a structured non-converged RootResult with TerminationReason.ZERO_DERIVATIVE (rather than raising an exception). Bisection rejects same-sign brackets with NumerionValidationError.",
    exercisePrompt:
      "From learning/exercises/EXERCISES.md: Implement a sign-preserving bisection loop using midpoint a + (b − a) / 2 and verify why (a + b) / 2 overflows near float64 max.",
    exerciseHint:
      "Test on a = 1e308, b = 1.5e308: (a + b) overflows to inf before dividing by 2, whereas a + (b - a) / 2 stays finite.",
  },
  {
    id: "integration",
    milestone: "M01",
    title: "Composite Quadrature — Trapezoidal & Simpson Rules",
    sourceModule: "src/numerion/integration.py",
    formulaTex: "S_n = \\frac{h}{3}\\left[f(x_0) + 4\\sum_{i\\text{ odd}} f(x_i) + 2\\sum_{i\\text{ even}} f(x_i) + f(x_n)\\right]",
    derivation:
      "Composite trapezoidal integrates piecewise linear interpolants across n subintervals of width h = (b − a)/n with global error O(h²) for C² integrands. Composite Simpson integrates piecewise quadratic interpolants over pairs of subintervals (requiring even n) and gains an extra order of cancellation to reach O(h⁴) for C⁴ integrands.",
    pseudocode: `function SIMPSON(f, a, b, n):
  require n >= 2 and n % 2 == 0
  h = (b - a) / n
  # NUMERION uses math.fsum for compensated summation
  terms = [f(a), f(b)]
  for i = 1 .. n - 1:
    w = 4 if i % 2 == 1 else 2
    terms.append(w * f(a + i * h))
  return (h / 3) * fsum(terms)`,
    complexity:
      "Both rules require exactly n + 1 function evaluations (O(n) time, O(1) extra memory with generator summation).",
    workedExample:
      "Integrating sin(x) on [0, π] (exact = 2) with n = 16: Trapezoidal error ≈ 6.4×10⁻³, Simpson error ≈ 2.6×10⁻⁶. Doubling n reduces errors by factors of 4 and 16 respectively.",
    failureInvestigation:
      "Non-smooth integrands (e.g., |x| on [−1, 1]) break C⁴ smoothness assumptions and drop Simpson from O(h⁴) down to O(h²) or worse. Odd n is rejected immediately by NumerionValidationError.",
    exercisePrompt:
      "From learning/derivations/DERIVATIONS.md: Show analytically that Simpson's rule is exact for all cubic polynomials (degree ≤ 3) even though it is constructed from degree-2 quadratics.",
    exerciseHint:
      "Evaluate the error term for f(x) = x³ on [−h, h]: odd symmetry causes the leading cubic error term to cancel identically.",
  },
  {
    id: "linalg",
    milestone: "M02",
    title: "Dense Pivoted LU Factorization & Conditioning",
    sourceModule: "src/numerion/linalg.py",
    formulaTex: "PA = LU, \\quad \\eta(A, \\hat{x}, b) = \\frac{\\|b - A\\hat{x}\\|_\\infty}{\\|A\\|_\\infty \\|\\hat{x}\\|_\\infty + \\|b\\|_\\infty}",
    derivation:
      "Gaussian elimination with partial pivoting selects the largest-magnitude entry in column k on or below the diagonal, recording row swaps in permutation vector pivots so A[pivots, :] ≈ L @ U up to IEEE-754 floating-point rounding error. Forward and backward triangular substitutions then solve Ly = Pb and Ux = y in O(n²) per right-hand side.",
    pseudocode: `function LU_FACTOR(A):
  U = copy(A); L = eye(n); pivots = [0..n-1]
  for k = 0 .. n - 1:
    p = argmax_{i >= k} |U[i, k]|
    if |U[p, k]| == 0: raise SingularMatrixError
    swap rows k, p in U, pivots, and L[:, :k]
    for i = k + 1 .. n - 1:
      L[i, k] = U[i, k] / U[k, k]
      U[i, k:] -= L[i, k] * U[k, k:]`,
    complexity:
      "Factorization: (2/3)n³ flops (O(n³)). Each subsequent lu_solve: 2n² flops (O(n²)), making reusable LU much faster than repeated gaussian_solve for multiple RHS vectors.",
    workedExample:
      "Solving a 4-node thermal network across Idle, Nominal, and Peak loads requires only 1 lu_factor(G) call followed by 3 O(n²) lu_solve calls, achieving normalized backward error < 10⁻¹⁵.",
    failureInvestigation:
      "A small residual ||b − Ax||∞ ≈ 10⁻¹⁵ does NOT guarantee small forward error ||x̂ − x|| / ||x|| when κ(A) is large (e.g., Hilbert matrices). Exact zero pivots raise SingularMatrixError.",
    exercisePrompt:
      "From learning/m02/EXERCISES.md: Construct a 2×2 matrix [[ε, 1], [1, 1]] with ε = 10⁻¹⁶ and demonstrate why unpivoted elimination loses all digits while partial pivoting preserves machine precision.",
    exerciseHint:
      "Without pivoting, multiplier 1/ε = 10¹⁶ causes 1 − 1/ε to round to −1/ε in IEEE 754 binary64.",
  },
  {
    id: "interpolation",
    milestone: "M02",
    title: "Barycentric Polynomial Interpolation & Runge Phenomenon",
    sourceModule: "src/numerion/interpolation.py",
    formulaTex: "p(x) = \\frac{\\sum_{j=0}^{n-1} \\frac{w_j}{x - x_j} y_j}{\\sum_{j=0}^{n-1} \\frac{w_j}{x - x_j}}, \\quad w_j = \\frac{1}{\\prod_{k \\ne j}(x_j - x_k)}",
    derivation:
      "The second barycentric form evaluates the unique degree-(n−1) Lagrange interpolating polynomial in O(n) per query after O(n²) weight precomputation, with log-space rescaling to prevent overflow/underflow on extreme domains.",
    pseudocode: `function BARYCENTRIC_EVAL(x, nodes, values, weights):
  require min(nodes) <= x <= max(nodes)   # no extrapolation
  if x == nodes[j]: return values[j]
  terms = weights / (x - nodes)
  return sum(terms * values) / sum(terms)`,
    complexity:
      "Weight precomputation: O(n²). Evaluation at m query points: O(m·n). Numerically stable when nodes are well-conditioned (e.g., Chebyshev-Lobatto).",
    workedExample:
      "Interpolating Runge's function 1/(1 + 25x²) on [−1, 1] with 15 nodes: equidistant nodes exhibit severe boundary oscillation (max error > 1.0), while Chebyshev-Lobatto nodes reduce max error below 0.03.",
    failureInvestigation:
      "High-degree interpolation of noisy data amplifies measurement noise rather than denoising it. NUMERION explicitly rejects out-of-domain extrapolation with NumerionValidationError.",
    exercisePrompt:
      "From learning/m02/LESSONS_01_TO_08.md: Explain why barycentric weights are invariant under uniform rescaling c·w_j and how NUMERION exploits this to avoid underflow on wide domains.",
    exerciseHint:
      "Any common constant factor c cancels identically between the numerator and denominator of the second barycentric formula.",
  },
  {
    id: "ode",
    milestone: "M03",
    title: "Explicit Fixed-Step ODE Solvers & Stability Regions",
    sourceModule: "src/numerion/ode.py",
    formulaTex: "y_{n+1} = y_n + \\frac{h}{6}(k_1 + 2k_2 + 2k_3 + k_4)",
    derivation:
      "Forward Euler (order 1, 1 eval/step), Explicit Midpoint RK2 (order 2, 2 evals/step), and Classical RK4 (order 4, 4 evals/step) advance y'(t) = f(t, y) across a fixed uniform grid. Applied to Dahlquist's test equation y' = λy, each yields an explicit stability polynomial R(z) with z = hλ.",
    pseudocode: `function RK4(f, t0, t1, y0, n_steps):
  h = (t1 - t0) / n_steps
  for n = 0 .. n_steps - 1:
    k1 = f(t, y)
    k2 = f(t + h/2, y + (h/2)*k1)
    k3 = f(t + h/2, y + (h/2)*k2)
    k4 = f(t + h, y + h*k3)
    y_next = y + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
    if not all_finite(y_next): return failure_prefix`,
    complexity:
      "Euler: n callbacks; RK2: 2n callbacks; RK4: 4n callbacks. At equal function-evaluation budgets on smooth problems, RK4 typically achieves orders-of-magnitude smaller error than Euler.",
    workedExample:
      "2D Harmonic Oscillator x'' + x = 0 over [0, 2π] with n = 60 steps: Euler spirals outward (energy grows), RK2 drifts mildly, while RK4 tracks the exact unit circle to ~10⁻⁵.",
    failureInvestigation:
      "Stiff systems (large negative λ) force tiny steps h ≤ |z*|/|λ| for explicit methods regardless of accuracy needs. Finite-time blow-up (y' = y²) stops cleanly and returns the validated failure prefix with ODETerminationReason.",
    exercisePrompt:
      "Historical Independent Exercise (learning/m03/INDEPENDENT_EXERCISES.md): Implement explicit Euler, Midpoint RK2, and Classical RK4 from first principles without consulting src/numerion/ode.py, verify exact callback counts (n, 2n, 4n), and reproduce the empirical slopes 1, 2, and 4 on y' = −y.",
    exerciseHint:
      "Guard against t_n + h drifting past t_end by snapping the final step timestamp to t_end and checking np.all(np.isfinite(...)) on every stage.",
  },
];

export const NOTEBOOK_CATALOGUE = [
  { id: "01", file: "notebooks/01_quickstart_and_numerical_contracts.ipynb", title: "Quickstart & Numerical Contracts", modules: "numerion.*" },
  { id: "02", file: "notebooks/02_root_finding_methods_and_failures.ipynb", title: "Root Finding Methods & Failure Modes", modules: "numerion.roots" },
  { id: "03", file: "notebooks/03_numerical_integration_and_convergence.ipynb", title: "Composite Quadrature & Convergence", modules: "numerion.integration" },
  { id: "04", file: "notebooks/04_linear_algebra_lu_pivoting_and_conditioning.ipynb", title: "LU Pivoting & Conditioning Diagnostics", modules: "numerion.linalg" },
  { id: "05", file: "notebooks/05_barycentric_interpolation_and_runge_phenomenon.ipynb", title: "Barycentric Interpolation & Runge Phenomenon", modules: "numerion.interpolation" },
  { id: "06", file: "notebooks/06_ode_solvers_accuracy_and_cost.ipynb", title: "ODE Solvers: Accuracy vs. Callback Cost", modules: "numerion.ode" },
  { id: "07", file: "notebooks/07_ode_stability_regions_and_stiffness.ipynb", title: "ODE Stability Regions & Stiffness Limits", modules: "numerion.ode" },
  { id: "08", file: "notebooks/08_applied_rc_circuit_simulation.ipynb", title: "Applied Case Study: RC Circuit Discharge", modules: "ode, interpolation, roots, integration" },
  { id: "09", file: "notebooks/09_applied_sensor_calibration_and_inversion.ipynb", title: "Applied Case Study: Synthetic Sensor Calibration", modules: "interpolation, roots" },
  { id: "10", file: "notebooks/10_applied_thermal_network_simulation.ipynb", title: "Applied Case Study: Lumped Thermal Network", modules: "linalg, ode, analysis" },
];
