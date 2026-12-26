# NUMERION M01-R2 — Independent Implementation Exercises

> **How to use these exercises**: Attempt each implementation from scratch in a separate scratch file **without importing `numerion`**. Hints are separated in `learning/exercises/HINTS.md`, and complete reference solutions are separated in `learning/exercises/SOLUTIONS.md`.

---

## Exercise 1: Implement Bisection From Scratch
- **Prerequisites**: Intermediate Value Theorem, IEEE-754 midpoint arithmetic, sign comparison without multiplication.
- **Problem Statement**: Implement a bracketed bisection solver that accepts `f`, `a`, `b`, `atol=1e-12`, `rtol=1e-12`, `max_iter=100`, detects midpoint stagnation (`m == a or m == b`), and reports candidate-specific enclosure $\max(x - a, b - x)$.
- **Expected Interface**: `my_bisect(f, a, b, *, atol=1e-12, rtol=1e-12, max_iter=100) -> dict` returning `root`, `residual`, `iterations`, `evals`, `converged`, `enclosure`.
- **Small Manual Calculation**: On $f(x) = x^2 - 2$, $[1, 2]$: $m_1 = 1.5$ ($f = 0.25 > 0 \to [1, 1.5]$), $m_2 = 1.25$ ($f = -0.4375 < 0 \to [1.25, 1.5]$), $m_3 = 1.375$ ($f = -0.109375 < 0 \to [1.375, 1.5]$).
- **Reference Cases**:
  - $x^2 - 2$ on $[1, 2]$ ($\sqrt{2} \approx 1.4142135623730951$).
  - Adjacent-float stagnation probe: $[a, b] = [1.0, \text{math.nextafter}(1.0, \infty)]$ with sign-changing callback `f = lambda x: -1.0 if x <= 1.0 else 2.0` and explicit tolerances `atol = 1.5e-16, rtol = 0.0` (must report stagnation rather than false convergence). Note two subtleties: (1) with default `rtol = 1e-12`, the positional tolerance $\text{atol} + \text{rtol}\,|x| \approx 10^{-12}$ exceeds $\text{ulp}(1.0) \approx 2.22\times 10^{-16}$, so the solver legitimately satisfies positional tolerance instead of stagnating; (2) bisection mathematically assumes $f$ is continuous on $[a, b]$ so the Intermediate Value Theorem guarantees a root in $(a, b)$—the piecewise-constant callback is used purely as a diagnostic probe for floating-point midpoint exhaustion, modeling any continuous function whose true root lies strictly between two adjacent binary64 numbers.
- **Expected Numerical Behavior**: Linear convergence ($|m_k - x^*| \le (b_0 - a_0)/2^k$ in exact arithmetic); ~40 iterations for $10^{-12}$ on $[1, 2]$.
- **Complexity**: $O(\log_2((b - a)/\text{tol}))$ evaluations, $O(1)$ memory (without trace).
- **Production Reading Checkpoint**: Compare with `src/numerion/roots.py` (`bisect`, `_bisect_enclosure`).

## Exercise 2: Implement Newton-Raphson From Its Mathematical Recurrence
- **Prerequisites**: First-order Taylor expansion, derivative evaluation, floating-point ULP spacing.
- **Problem Statement**: Implement Newton's recurrence $x_{k+1} = x_k - f(x_k)/f'(x_k)$ with cached `f(x_k)`, exact zero-derivative guard, and unchanged-iterate stagnation detection (`x_next == x` with nonzero residual).
- **Expected Interface**: `my_newton(f, df, x0, *, atol=1e-12, rtol=1e-12, max_iter=50) -> dict`.
- **Small Manual Calculation**: $f(x) = x^2 - 2$, $f'(x) = 2x$, $x_0 = 1.5$: $x_1 = 1.5 - 0.25/3 = 1.416\overline{6}$, $x_2 = 1.414215686\dots$, $x_3 = 1.4142135623746899$.
- **Reference Cases**: $x^2 - 2$ ($x_0 = 1.5$); $(x - 1)^2$ ($x_0 = 2.0$, linear convergence); $x^3 - 2x + 2$ ($x_0 = 0.0$, 2-cycle $0 \leftrightarrow 1$).
- **Expected Numerical Behavior**: Quadratic convergence near simple smooth roots (special cases like linear functions converge in 1 step); degrades to linear on multiple roots.
- **Complexity**: 1 `f` + 1 `df` evaluation per iteration; $O(1)$ memory.
- **Production Reading Checkpoint**: Compare with `src/numerion/roots.py` (`newton`).

## Exercise 3: Implement Secant Without Consulting the Production Solver
- **Prerequisites**: Finite-difference slope approximation, catastrophic cancellation, `math.frexp`/`math.ldexp`.
- **Problem Statement**: Implement the secant update from two distinct seeds `x0, x1`, guarding `f(x_k) == f(x_{k-1})` and relative denominator cancellation `|f1 - f0| <= 10 * eps * max(|f1|, |f0|)`, and balancing `(fx1 * dx) / denom` via binary exponents.
- **Expected Interface**: `my_secant(f, x0, x1, *, atol=1e-12, rtol=1e-12, max_iter=50) -> dict`.
- **Small Manual Calculation**: $f(x) = x^2 - 2$, $x_0 = 1, x_1 = 2$ ($f_0 = -1, f_1 = 2$): $x_2 = 2 - 2(1)/(3) = 4/3 \approx 1.3333$, $f_2 = -2/9$; $x_3 = 4/3 - (-2/9)(-2/3)/(-20/9) = 1.4$.
- **Reference Cases**: $x^2 - 2$ ($x_0 = 1, x_1 = 2$); extreme-scale step `fx0 = 5e299, fx1 = 1e300, dx = 1e-300` (exact step `2e-300`).
- **Expected Numerical Behavior**: Superlinear convergence ($p \approx 1.618$) under suitable nondegenerate local assumptions ($f'(x^*) \ne 0, f''(x^*) \ne 0$, close seeds).
- **Complexity**: 1 `f` evaluation per iteration (after 2 initial evaluations); $O(1)$ memory.
- **Production Reading Checkpoint**: Compare with `src/numerion/roots.py` (`secant`, `_secant_balanced_step`).

## Exercise 4: Implement Composite Trapezoidal Integration
- **Prerequisites**: Linear interpolation, composite quadrature weights, `math.fsum`.
- **Problem Statement**: Implement composite trapezoidal integration using integer weights `(1, 2, ..., 2, 1)` streamed into `math.fsum` and exponent-balanced final scaling `(h * S) / 2`, supporting reversed bounds `a > b`.
- **Expected Interface**: `my_trapezoidal(f, a, b, n) -> float`.
- **Small Manual Calculation**: $\int_0^1 x^2\,dx$ with $n = 2$ ($h = 0.5$): $\frac{0.5}{2}(0 + 2(0.25) + 1) = 0.375$ (exact $1/3$, signed error $-1/24$).
- **Reference Cases**: $\int_0^\pi \sin(x)\,dx = 2$; $\int_0^1 u\,dx = u$ where $u = \text{math.ulp}(0.0)$.
- **Expected Numerical Behavior**: Exact for affine functions; $O(h^2)$ for $f \in C^2[a, b]$.
- **Complexity**: $n + 1$ evaluations, $O(n)$ time, $O(1)$ auxiliary memory with streaming `math.fsum`.
- **Production Reading Checkpoint**: Compare with `src/numerion/integration.py` (`trapezoidal`, `_balanced_mul_div`).

## Exercise 5: Implement Composite Simpson's 1/3 Rule
- **Prerequisites**: Quadratic Lagrange interpolation, even-$n$ requirement, streaming summation.
- **Problem Statement**: Implement composite Simpson's 1/3 rule validating even `n >= 2` before equal-bounds handling, using weights `(1, 4, 2, ..., 4, 1)` and exponent-balanced `(h * S) / 3`.
- **Expected Interface**: `my_simpson(f, a, b, n) -> float`.
- **Small Manual Calculation**: $\int_0^2 x^3\,dx$ with $n = 2$ ($h = 1$): $\frac{1}{3}(0 + 4(1) + 8) = 4$ (exact).
- **Reference Cases**: $\int_0^2 (x^3 - 2x^2 + 3x + 1)\,dx = 20/3$; $\int_0^{2u} 10^{300}\,dx \approx 9.881312916824931 \times 10^{-24}$.
- **Expected Numerical Behavior**: Exact for cubics; $O(h^4)$ for $f \in C^4[a, b]$.
- **Complexity**: $n + 1$ evaluations, $O(n)$ time, $O(1)$ memory.
- **Production Reading Checkpoint**: Compare with `src/numerion/integration.py` (`simpson`).

## Exercise 6: Implement Absolute and Relative Error Functions
- **Prerequisites**: Floating-point overflow, zero-reference conventions.
- **Problem Statement**: Implement `my_abs_error(approx, ref)` and `my_rel_error(approx, ref)` with `(0.0, 0.0) -> 0.0`, `(nonzero, 0.0) -> ZeroDivisionError`, and overflow detection.
- **Expected Interface**: `my_abs_error(approx, ref) -> float`, `my_rel_error(approx, ref) -> float`.
- **Small Manual Calculation**: `abs_error(1.1, 1.0) = 0.1`, `rel_error(1.1, 1.0) = 0.1`, `abs_error(1e308, -1e308)` overflows.
- **Reference Cases**: `(0.0, 0.0)`, `(1e-12, 0.0)`, `(1e308, 1e-308)`.
- **Expected Numerical Behavior**: Exact zero on identical inputs; explicit failure on overflow.
- **Complexity**: $O(1)$ time and space.
- **Production Reading Checkpoint**: Compare with `src/numerion/analysis.py` (`absolute_error`, `relative_error`).

## Exercise 7: Implement Empirical Convergence-Order Estimation
- **Prerequisites**: Sterbenz's Lemma, `math.log1p`, logarithmic ratio antisymmetry.
- **Problem Statement**: Implement `my_convergence_order(hs, errs)` using a subnormal-safe Sterbenz check (`hi - lo <= lo`) to compute $\ln(e_{k-1}/e_k) / \ln(h_{k-1}/h_k)$, preserving finite zero and negative orders and returning `None` on zero errors or non-finite ratios.
- **Expected Interface**: `my_convergence_order(step_sizes, errors) -> tuple[float | None, ...]`.
- **Small Manual Calculation**: `hs = [0.5, 0.25]`, `errs = [0.25, 0.0625]` $\implies \ln(4)/\ln(2) = 2.0$.
- **Reference Cases**: Adjacent large floats `[1e100, nextafter(1e100, 0.0)]`; widely separated `[1e300, 1e-300]`; subnormals `[2u, u]`.
- **Expected Numerical Behavior**: Recovers finite ratios where naive `log(a) - log(b)` cancels to `0.0` or `a / b` overflows.
- **Complexity**: $O(m)$ for $m$ refinement levels.
- **Production Reading Checkpoint**: Compare with `src/numerion/analysis.py` (`_log_ratio`, `estimate_convergence_order`).

## Exercise 8: Investigate Floating-Point Stagnation
- **Prerequisites**: ULP spacing, bisection enclosure, Newton step absorption.
- **Problem Statement**: Reproduce and analyze both:
  1. Bisection midpoint stagnation on `[1.0, math.nextafter(1.0, math.inf)]` with `atol = 1.5e-16, rtol = 0.0` and on `[0.0, math.ulp(0.0)]` with `atol = 0.0, rtol = 1e-12`.
  2. Newton unchanged-iterate stagnation on the mathematically consistent, rootless function-derivative pair:
     ```python
     f = lambda x: 2.0 + math.sin(1e300 * (x - 1.0))
     df = lambda x: 1e300 * math.cos(1e300 * (x - 1.0))
     x0 = 1.0
     ```
- **Expected Interface**: Standalone script printing `ulp(x0)`, `f(x0)`, `df(x0)`, proposed step `f(x0) / df(x0)`, actual `x_next - x0`, and termination status.
- **Small Manual Calculation**: Since $\sin(\cdot) \ge -1$, $f(x) \ge 1$ everywhere and has **no real root**. At $x_0 = 1.0$, $f(1.0) = 2.0$ and $f'(1.0) = 10^{300}$, so the Newton correction is $\Delta x = 2 \times 10^{-300}$. Because $\tfrac{1}{2}\text{ulp}(1.0) \approx 1.11 \times 10^{-16} \gg 2 \times 10^{-300}$, the update rounds away completely (`1.0 - 2e-300 == 1.0`).
- **Reference Cases**: Compare half-width vs full-width enclosure on `[0.0, math.ulp(0.0)]` (`0.0` vs `5e-324`); verify that `x_next == x0` with nonzero residual `f(x0) = 2.0` reports stagnation rather than `TOLERANCE_MET`.
- **Expected Numerical Behavior**: Demonstrates that an unchanged iterate with a nonzero residual does **not** establish convergence.
- **Complexity**: $O(1)$.
- **Production Reading Checkpoint**: `tests/regression/test_regression_m01.py` (`test_nu_d012_*`, `test_nu_d013_*`).

## Exercise 9: Investigate Quadrature Underflow, Grid Distortion & Tolerance Rounding (NU-D016, NU-D017 & NU-D023)
- **Prerequisites**: Binary64 subnormals, ULP spacing at large offsets, uniform-grid quadrature assumptions, relative-tolerance arithmetic.
- **Problem Statement**: Write a script reproducing (a) the four NU-D016 intermediate-underflow cases (`0.5 * u` and `h / 3` underflowing to `0.0`), (b) the NU-D017 distorted-grid cases (`[1e16, 1e16 + 6], n = 2` and `[0, 3u], n = 2`), and (c) the NU-D023 subnormal tolerance-rounding trap (`[0, 1001*u], n = 2` where `0.001 * (500*u) == u` masks a `0.002` distortion), comparing naive formulas against exact rational (`fractions.Fraction`) integrals.
- **Expected Interface**: Standalone diagnostic script printing exact integral, naive float64 result, actual node spacings, `abs(dx - h) > 1e-3 * abs(h)`, and `abs(dx - h) / abs(h) > 1e-3`.
- **Small Manual Calculation**: On `[1e16, 1e16 + 6], n = 2`, $\text{ulp}(10^{16}) = 2.0$, so midpoint `1e16 + 3.0` rounds to `1e16 + 4.0`, distorting subinterval widths from `(3, 3)` to `(4, 2)` (33.3% error). On `[0, 1001*u], n = 2`, $h = 500u$ and $dx_2 = 501u$, so the true relative distortion is $1/500 = 0.002 > 0.001$, yet `0.001 * (500*u)` rounds up to `u`!
- **Reference Cases**: Exact integral of $x - 10^{16}$ on $[10^{16}, 10^{16} + 6]$ is `18` (naive trap `21`, naive Simpson `22`); exact integral of $10^{300}$ on $[0, 1001u]$ is `4.945597114870878e-21` (distorted trap/Simpson give `4.9406564584124654e-21`).
- **Expected Numerical Behavior**: Shows why uniform-grid quadrature must reject materially distorted grids *and* why even validation checks must avoid subnormal tolerance rounding.
- **Complexity**: $O(1)$.
- **Production Reading Checkpoint**: `src/numerion/integration.py` (`_exceeds_relative_distortion`, `_compute_step_size`, `_validate_spacing`, `_balanced_mul_div`).
