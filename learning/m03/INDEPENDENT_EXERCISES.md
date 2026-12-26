# NUMERION M03 Independent Build-From-Scratch Exercises (18 Problems)

All 18 exercises below are designed to be solved **from scratch without importing `numerion`** (using only Python standard library modules and NumPy where specified). Each exercise specifies an exact function interface, prerequisites, a worked manual example, expected output, time/space complexity, test expectations, hints, and a source-reading checkpoint inside `src/numerion/ode.py`.

See `INDEPENDENT_SOLUTIONS.md` for complete standalone reference implementations that do not import `numerion`.

---

## Exercise 1: Forward Euler Scalar Integrator
- **Function interface**: `my_euler_scalar(f, t0: float, t1: float, y0: float, n_steps: int) -> tuple[list[float], list[float]]`
- **Prerequisites**: Lesson 01–02 (IVP formulation, Forward Euler).
- **Manual example**: $y' = y$, $y(0) = 1$, $t \in [0, 1]$, $N = 2$ ($h = 0.5$): $y_0 = 1.0$, $y_1 = 1.0 + 0.5(1.0) = 1.5$, $y_2 = 1.5 + 0.5(1.5) = 2.25$.
- **Expected output**: `([0.0, 0.5, 1.0], [1.0, 1.5, 2.25])`.
- **Complexity**: Time $\mathcal{O}(N)$, Space $\mathcal{O}(N)$.
- **Test expectations**: Matches exact $(1 + h)^N$ on $y' = y$; raises `ValueError` for `n_steps <= 0`.
- **Hints**: Use affine grid `t_i = t0 + (t1 - t0) * i / n_steps` rather than repeated `t += h`.
- **Source-reading checkpoint**: Compare with `euler()` and `_build_time_grid()` in `src/numerion/ode.py`.

## Exercise 2: Explicit Midpoint (RK2) Scalar Integrator
- **Function interface**: `my_rk2_scalar(f, t0: float, t1: float, y0: float, n_steps: int) -> tuple[list[float], list[float]]`
- **Prerequisites**: Lesson 04 (Explicit Midpoint vs. Heun).
- **Manual example**: $y' = y$, $y(0) = 1$, $t \in [0, 1]$, $N = 1$ ($h = 1.0$): $k_1 = 1.0$, $y_{\text{mid}} = 1.5$, $k_2 = 1.5$, $y_1 = 1.0 + 1.0(1.5) = 2.5$.
- **Expected output**: `([0.0, 1.0], [1.0, 2.5])`.
- **Complexity**: Time $\mathcal{O}(N)$ ($2N$ evaluations), Space $\mathcal{O}(N)$.
- **Test expectations**: Exact on $y' = 2t$ (quadratic exactness); distinguishes Midpoint from Heun on $y' = t^2 + y^2$.
- **Hints**: Evaluate $k_2$ at $(t_n + h/2, y_n + (h/2) k_1)$, never at $(t_n + h, y_n + h k_1)$.
- **Source-reading checkpoint**: Compare with `rk2()` in `src/numerion/ode.py`.

## Exercise 3: Classical 4-Stage RK4 Scalar Integrator
- **Function interface**: `my_rk4_scalar(f, t0: float, t1: float, y0: float, n_steps: int) -> tuple[list[float], list[float]]`
- **Prerequisites**: Lesson 05 (Classical RK4).
- **Manual example**: $y' = 4t^3$, $y(0) = 0$, $t \in [0, 1]$, $N = 1$: $k_1 = 0$, $k_2 = k_3 = 0.5$, $k_4 = 4.0$, $y_1 = \frac{1}{6}(0 + 1 + 1 + 4) = 1.0$.
- **Expected output**: `([0.0, 1.0], [0.0, 1.0])`.
- **Complexity**: Time $\mathcal{O}(N)$ ($4N$ evaluations), Space $\mathcal{O}(N)$.
- **Test expectations**: Integrates any degree-$\le 3$ polynomial $f(t, y) = g(t)$ to machine precision in $N = 1$ step.
- **Hints**: Use `math.fsum([k1, 2.0 * k2, 2.0 * k3, k4])` for the weighted sum to avoid cancellation drift.
- **Source-reading checkpoint**: Compare with `rk4()` and `_rk4_update_scalar()` in `src/numerion/ode.py`.

## Exercise 4: Empirical Convergence Order Estimator
- **Function interface**: `empirical_orders(step_sizes: list[float], errors: list[float]) -> list[float]`
- **Prerequisites**: Lesson 03 (Local vs. Global Truncation Error).
- **Manual example**: `h = [0.2, 0.1, 0.05]`, `e = [0.04, 0.01, 0.0025]` $\implies p_i = \log(e_i / e_{i+1}) / \log(h_i / h_{i+1}) = [2.0, 2.0]$.
- **Expected output**: `[2.0, 2.0]`.
- **Complexity**: Time $\mathcal{O}(M)$, Space $\mathcal{O}(M)$ for $M$ grid levels.
- **Test expectations**: Returns $\approx 1.0, 2.0, 4.0$ on smooth IVP errors from Euler, RK2, RK4.
- **Hints**: Guard against zero error (`e <= 0`) before calling `math.log`.
- **Source-reading checkpoint**: Compare with `experiments/m03/exp_m03_verification.py`.

## Exercise 5: Vector System RK4 with Callback Isolation
- **Function interface**: `my_rk4_vector(f, t0: float, t1: float, y0: list[float], n_steps: int) -> tuple[np.ndarray, np.ndarray]`
- **Prerequisites**: Lesson 06 & Lesson 10 (Systems & Callback Isolation).
- **Manual example**: Harmonic oscillator $y' = [y_1, -y_0]$, $y(0) = [1, 0]$, $t \in [0, 2\pi]$, $N = 100$.
- **Expected output**: `t.shape == (101,)`, `y.shape == (101, 2)`, `y[-1] ≈ [1.0, 0.0]`.
- **Complexity**: Time $\mathcal{O}(N d)$, Space $\mathcal{O}(N d)$.
- **Test expectations**: Passes even when callback reuses a single global mutable NumPy buffer or attempts to mutate input `y`.
- **Hints**: Pass a read-only copy (`arr.setflags(write=False)`) into `f` and copy `np.array(f(...), dtype=np.float64, copy=True)` immediately.
- **Source-reading checkpoint**: Compare with `_eval_rhs_vector()` in `src/numerion/ode.py`.

## Exercise 6: Higher-Order ODE Reduction (Damped Driven Pendulum)
- **Function interface**: `pendulum_rhs(t: float, y: np.ndarray, damping: float = 0.1, drive: float = 0.2) -> np.ndarray`
- **Prerequisites**: Lesson 06 (Reducing $m$-th order ODEs).
- **Manual example**: $\theta'' + 0.1 \theta' + \sin(\theta) = 0.2 \cos(t)$ at $t = 0, y = [0.0, 1.0]$ gives $[1.0, 0.1]$.
- **Expected output**: `np.array([1.0, 0.1])`.
- **Complexity**: Time $\mathcal{O}(1)$, Space $\mathcal{O}(1)$.
- **Test expectations**: Length-2 float64 vector matching $[\theta', 0.2\cos(t) - 0.1\theta' - \sin(\theta)]$.
- **Hints**: Set $y_0 = \theta$ and $y_1 = \theta'$.
- **Source-reading checkpoint**: Compare with `examples/ode_harmonic_oscillator.py`.

## Exercise 7: Stability Polynomial Evaluator
- **Function interface**: `stability_factor(method: str, z: complex) -> complex`
- **Prerequisites**: Lesson 07 (Dahlquist Test Equation).
- **Manual example**: `stability_factor("euler", -1+0j) == 0j`, `stability_factor("rk2", -2+0j) == 1+0j`, `stability_factor("rk4", 0j) == 1+0j`.
- **Expected output**: Complex amplification factor $R(z)$.
- **Complexity**: Time $\mathcal{O}(1)$, Space $\mathcal{O}(1)$.
- **Test expectations**: $|R_1(-2)| = 1$, $|R_2(-2)| = 1$, $|R_4(-2.7852935634)| \approx 1$.
- **Hints**: Use Horner's scheme for $R_4(z) = 1 + z(1 + z(\frac{1}{2} + z(\frac{1}{6} + \frac{z}{24})))$.
- **Source-reading checkpoint**: Compare with `experiments/m03/exp_m03_stability_regions.py`.

## Exercise 8: Bisection Finder for RK4 Negative Real Stability Boundary $z^*$
- **Function interface**: `find_rk4_real_stability_bound(tol: float = 1e-14) -> float`
- **Prerequisites**: Lesson 07 + Bisection root-finding.
- **Manual example**: Bracket $g(z) = 1 + \frac{z}{2} + \frac{z^2}{6} + \frac{z^3}{24}$ on $[-3.0, -2.0]$ where $g(-3) = -0.125 < 0$ and $g(-2) = 1/3 > 0$.
- **Expected output**: `-2.785293563405281...` (within $10^{-14}$).
- **Complexity**: Time $\mathcal{O}(\log_2(1/\text{tol}))$, Space $\mathcal{O}(1)$.
- **Test expectations**: $|R_4(z^*) - 1| < 10^{-13}$ and $z^* \in (-2.7852936, -2.7852935)$.
- **Hints**: Factor out $z$ from $R_4(z) - 1 = 0$ so the root at $z = 0$ does not interfere.
- **Source-reading checkpoint**: Compare with `E-M03-12` in `experiments/m03/exp_m03_verification.py`.

## Exercise 9: Harmonic Oscillator Energy Drift Tracker
- **Function interface**: `oscillator_energy_drift(y: np.ndarray) -> np.ndarray`
- **Prerequisites**: Lesson 09 (Non-Symplectic Energy Drift).
- **Manual example**: For `y = [[1.0, 0.0], [1.0, -0.1]]`, $E_0 = 0.5$, $E_1 = 0.505$, drift $= [0.0, 0.005]$.
- **Expected output**: 1D float64 array of $E(t_n) - E(t_0)$.
- **Complexity**: Time $\mathcal{O}(N)$, Space $\mathcal{O}(N)$.
- **Test expectations**: Positive monotonic drift for Euler ($E_{n+1} = (1 + h^2) E_n$), negative slight damping for RK4.
- **Hints**: $E_n = \frac{1}{2}(y_{n,0}^2 + y_{n,1}^2)$.
- **Source-reading checkpoint**: Compare with `E-M03-06` in `experiments/m03/exp_m03_verification.py`.

## Exercise 10: Stiff System Stability Step-Count Calculator
- **Function interface**: `min_stable_steps(t_span: tuple[float, float], min_neg_eigenvalue: float, method: str) -> int`
- **Prerequisites**: Lesson 08 (Stiffness).
- **Manual example**: `t_span = (0.0, 1.0)`, `min_neg_eigenvalue = -500.0`, `method = "euler"` $\implies \lceil 500 / 2 \rceil = 250$.
- **Expected output**: `250` for Euler/RK2; `180` for RK4 ($\lceil 500 / 2.7852935634 \rceil$).
- **Complexity**: Time $\mathcal{O}(1)$, Space $\mathcal{O}(1)$.
- **Test expectations**: Raises `ValueError` for non-negative eigenvalue or unknown method.
- **Hints**: $h \le |z^*| / |\lambda_{\min}| \implies N = \lceil |t_1 - t_0| \cdot |\lambda_{\min}| / |z^*| \rceil$.
- **Source-reading checkpoint**: Compare with `E-M03-07` in `experiments/m03/exp_m03_verification.py`.

## Exercise 11: Backward-Time Reversibility Verifier
- **Function interface**: `backward_reversibility_error(solver, f, t0: float, t1: float, y0: float, n_steps: int) -> float`
- **Prerequisites**: Lesson 07 & backward integration ($t_1 < t_0$).
- **Manual example**: Integrate $y' = -y$ from $0 \to 1$ then $1 \to 0$ with RK4 ($N = 100$) and measure $|y_{\text{back}} - y_0|$.
- **Expected output**: Float error $\mathcal{O}(h^p)$ ($\sim 10^{-11}$ for RK4 at $N = 100$).
- **Complexity**: Time $\mathcal{O}(N)$, Space $\mathcal{O}(N)$.
- **Test expectations**: Error shrinks by $16\times$ when $N$ doubles under RK4.
- **Hints**: Simply pass `(t1, t0)` and the forward final state `y_fwd[-1]` into the second call.
- **Source-reading checkpoint**: Compare with `E-M03-04` in `experiments/m03/exp_m03_verification.py`.

## Exercise 12: Equal-Evaluation-Budget Comparison Harness
- **Function interface**: `compare_equal_budget(f, exact_y1: float, t0: float, t1: float, y0: float, eval_budget: int) -> dict[str, float]`
- **Prerequisites**: Lesson 02–05 (Evaluation budgets: $N$, $N/2$, $N/4$).
- **Manual example**: `eval_budget = 400` runs Euler ($N = 400$), RK2 ($N = 200$), RK4 ($N = 100$) on $y' = -y, y(0) = 1$ on $[0, 2]$.
- **Expected output**: Dict `{"euler": ..., "rk2": ..., "rk4": ...}` with `rk4 < rk2 < euler` by orders of magnitude.
- **Complexity**: Time $\mathcal{O}(\text{eval\_budget})$, Space $\mathcal{O}(\text{eval\_budget})$.
- **Test expectations**: Raises `ValueError` if `eval_budget` is not divisible by 4.
- **Hints**: Check `eval_budget % 4 == 0` first.
- **Source-reading checkpoint**: Compare with `E-M03-11` in `experiments/m03/exp_m03_verification.py`.

## Exercise 13: Affine Overflow-Safe Time Grid & Distortion Guard
- **Function interface**: `build_validated_grid(t0: float, t1: float, n_steps: int, require_midpoints: bool = False) -> tuple[np.ndarray, float]`
- **Prerequisites**: Lesson 10 (IEEE-754 Grid Integrity).
- **Manual example**: `build_validated_grid(-1e308, 1e308, 4)` succeeds with `h_nom = 5e307`; `build_validated_grid(1e16, 1e16 + 2.0, 4)` raises `ArithmeticError`.
- **Expected output**: Monotonic grid array of length `n_steps + 1` and nominal step size `h_nom`.
- **Complexity**: Time $\mathcal{O}(N)$, Space $\mathcal{O}(N)$.
- **Test expectations**: Rejects distorted grids ($|dt_i - h_{\text{nom}}| > 10^{-3} |h_{\text{nom}}|$) and unresolvable midpoints.
- **Hints**: Compute `h_nom = (t1 / n_steps) - (t0 / n_steps)` and `t_i = (1 - i/N)*t0 + (i/N)*t1`.
- **Source-reading checkpoint**: Compare with `_build_time_grid()` in `src/numerion/ode.py`.

## Exercise 14: Owned Valid-Prefix Failure Handler
- **Function interface**: `integrate_with_prefix_ownership(f, t0: float, t1: float, y0: float, n_steps: int) -> dict`
- **Prerequisites**: Lesson 10 (Valid-Prefix Ownership & Blowup Detection).
- **Manual example**: $y' = y^2, y(0) = 1$ on $[0, 1.5]$ with $N = 150$: stops on non-finite state and returns owned copied prefix (`t.base is None`, `y.base is None`).
- **Expected output**: Dict with `success=False`, `steps_taken < n_steps`, `t.base is None`, `y.base is None`.
- **Complexity**: Time $\mathcal{O}(k)$ where $k$ is failing step, Space $\mathcal{O}(k)$ after copy.
- **Test expectations**: `res["t"].base is None` and `res["t"].nbytes == (steps_taken + 1) * 8`.
- **Hints**: Return `t[:k+1].copy()` instead of the view `t[:k+1]`.
- **Source-reading checkpoint**: Compare with `euler()` failure prefix handling in `src/numerion/ode.py`.

## Exercise 15: Wider-Type Conversion & Distinct-Endpoint Collapse Guard (NU-D041)
- **Function interface**: `validate_real_and_endpoints(t0_raw, t1_raw) -> tuple[float, float]`
- **Prerequisites**: Lesson 11 (NU-D041 Conversion Integrity).
- **Manual example**: `validate_real_and_endpoints(2**53, 2**53 + 1)` raises `ArithmeticError` (distinct inputs collapse to identical float64), while `validate_real_and_endpoints(3.0, 3.0)` returns `(3.0, 3.0)`.
- **Expected output**: Pair of finite float64 values or `ArithmeticError` on silent collapse/underflow.
- **Complexity**: Time $\mathcal{O}(1)$, Space $\mathcal{O}(1)$.
- **Test expectations**: Rejects `(2**53, 2**53 + 1)` and `Fraction(1, 10**400)` while accepting `(3.0, 3.0)`.
- **Hints**: Check `t0_raw != t1_raw` before float64 conversion; if `float(t0_raw) == float(t1_raw)` while `t0_raw != t1_raw`, raise immediately.
- **Source-reading checkpoint**: Compare with `_convert_real_scalar()` and `_raw_endpoints_distinct()` in `src/numerion/ode.py`.

## Exercise 16: Exact Cancellation Linear Update (NU-D039)
- **Function interface**: `exact_linear_update(y: float, dt: float, k: float) -> float`
- **Prerequisites**: Lesson 11 (NU-D039 False Exact-Zero Cancellation).
- **Manual example**: $a = 2^{-970}, \varepsilon = 2^{-52}, h = 1 + \varepsilon, k = a(1 - \varepsilon), y = -a$: mathematically $y + h k = -a \varepsilon^2 = -2^{-1074} = -\text{ulp}(0.0)$, NOT `0.0`!
- **Expected output**: `-5e-324` (`-math.ulp(0.0)`), never `0.0`.
- **Complexity**: Time $\mathcal{O}(1)$, Space $\mathcal{O}(1)$.
- **Test expectations**: Recovers `-math.ulp(0.0)` on NU-D039 Counterexample A and raises `ArithmeticError` when an unrepresentable subnormal intermediate is produced.
- **Hints**: Use `math.frexp` / exact integer mantissas (`m * 2^e`) to evaluate `y + dt * k` exactly when `y` and `dt * k` cancel.
- **Source-reading checkpoint**: Compare with `_exact_linear_cancellation_scalar()` in `src/numerion/ode.py`.

## Exercise 17: Compensated RK4 Weighted Accumulation (NU-D040)
- **Function interface**: `compensated_rk4_increment(dt: float, k1: float, k2: float, k3: float, k4: float) -> float`
- **Prerequisites**: Lesson 11 (NU-D040 RK4 Weighted Accumulation).
- **Manual example**: $f(t, y) = 10^{100}(1 - 2t) + 1$ on $[0, 1]$: $k_1 = 10^{100} + 1$, $k_2 = k_3 = 1$, $k_4 = -10^{100} + 1$. Naive `k1 + 2*k2 + 2*k3 + k4` loses `2*k2 + 2*k3 = 4` and yields `0.0`, whereas compensated `math.fsum([k1, 2*k2, 2*k3, k4]) / 6` recovers `2/3`!
- **Expected output**: `0.6666666666666666` (`2.0 / 3.0`), not `0.0`.
- **Complexity**: Time $\mathcal{O}(1)$, Space $\mathcal{O}(1)$.
- **Test expectations**: Recovers `2/3` on NU-D040 Counterexample A without re-evaluating `f`.
- **Hints**: Use `math.fsum` on the four weighted terms (or exponent-shifted `math.frexp` terms when `2*k` overflows).
- **Source-reading checkpoint**: Compare with `_rk4_update_scalar()` and `_balanced_rk4_update_scalar()` in `src/numerion/ode.py`.

## Exercise 18: Exponent-Balanced RK4 Update for Overflowing Slopes
- **Function interface**: `balanced_rk4_update(y: float, dt: float, k1: float, k2: float, k3: float, k4: float) -> float`
- **Prerequisites**: Lesson 10 (Exponent-Balanced Updates).
- **Manual example**: `y = 0.0`, `dt = 1e-307`, `k1 = k2 = k3 = k4 = 1e308`. Naive `2.0 * k2` overflows float64 (`2e308 > 1.7977e308`), yet `dt * (k1 + 2*k2 + 2*k3 + k4) / 6 = 10.0`.
- **Expected output**: `10.0` (exact finite float64).
- **Complexity**: Time $\mathcal{O}(1)$, Space $\mathcal{O}(1)$.
- **Test expectations**: Returns `10.0` for `dt = 1e-307, k = 1e308` without intermediate overflow; raises `OverflowError` if final update genuinely exceeds `float_info.max`.
- **Hints**: Decompose `k_i` via `math.frexp`, shift by `e_max` before `math.fsum`, add `e_dt + e_w - e_6`, and reconstruct via `math.ldexp`.
- **Source-reading checkpoint**: Compare with `_balanced_rk4_update_scalar()` in `src/numerion/ode.py`.
