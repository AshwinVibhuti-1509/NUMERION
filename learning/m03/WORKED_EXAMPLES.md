# NUMERION M03 Worked Examples

## Worked Example 1: One Step of Euler, Midpoint RK2, and Classical RK4 by Hand

**Problem**: Solve $y' = t + y$, $y(0) = 1$, on $[0, 0.5]$ with $N = 1$ ($h = 0.5$).
Exact solution: $y(t) = 2 e^t - t - 1$, so $y(0.5) = 2 e^{0.5} - 1.5 \approx 1.7974425414002564$.

1. **Forward Euler**:
   - $k_1 = f(0, 1) = 0 + 1 = 1$.
   - $y_1 = 1 + 0.5 \times 1 = \mathbf{1.5}$ (error $\approx 0.2974$).
2. **Explicit Midpoint RK2**:
   - $k_1 = f(0, 1) = 1$.
   - $t_{\text{mid}} = 0.25$, $y_{\text{mid}} = 1 + 0.25 \times 1 = 1.25$.
   - $k_2 = f(0.25, 1.25) = 1.5$.
   - $y_1 = 1 + 0.5 \times 1.5 = \mathbf{1.75}$ (error $\approx 0.0474$).
3. **Classical RK4**:
   - $k_1 = f(0, 1) = 1$.
   - $k_2 = f(0.25, 1 + 0.25 \times 1) = f(0.25, 1.25) = 1.5$.
   - $k_3 = f(0.25, 1 + 0.25 \times 1.5) = f(0.25, 1.375) = 1.625$.
   - $k_4 = f(0.5, 1 + 0.5 \times 1.625) = f(0.5, 1.8125) = 2.3125$.
   - $y_1 = 1 + \frac{0.5}{6}(1 + 2(1.5) + 2(1.625) + 2.3125) = 1 + \frac{9.5625}{12} = \mathbf{1.796875}$ (error $\approx 5.68 \times 10^{-4}$).

## Worked Example 2: Distinguishing Midpoint RK2 from Heun's Method

**Problem**: Solve $y' = t^2 + y^2$, $y(0) = 1$, $h = 0.5$ ($N = 1$).

- **Midpoint RK2 (`numerion.rk2`)**:
  - $k_1 = 0^2 + 1^2 = 1$.
  - $y_{\text{mid}} = 1 + 0.25(1) = 1.25$, $t_{\text{mid}} = 0.25$.
  - $k_2 = 0.25^2 + 1.25^2 = 0.0625 + 1.5625 = 1.625$.
  - $y_1 = 1 + 0.5(1.625) = \mathbf{1.8125}$.
- **Heun's Method** (NOT what `numerion.rk2` computes):
  - $k_1 = 1$, $y_{\text{pred}} = 1 + 0.5(1) = 1.5$, $k_2 = 0.5^2 + 1.5^2 = 2.5$.
  - $y_1^{\text{Heun}} = 1 + 0.25(1 + 2.5) = \mathbf{1.875} \ne 1.8125$.

## Worked Example 3: Empirical Convergence Order with `estimate_convergence_order`

Solving $y' = y, y(0) = 1$ on $[0, 1]$ with $N \in \{20, 40, 80, 160\}$ ($h = 1/N$):

- Halving $h$ divides Euler error by $\approx 2$ ($p \approx 1.00$), RK2 error by $\approx 4$ ($p \approx 2.00$), and RK4 error by $\approx 16$ ($p \approx 4.00$).
- Passing `(step_sizes, errors)` into `numerion.estimate_convergence_order(hs, errs)` recovers `~1.00`, `~2.00`, and `~4.00` directly.

## Worked Example 4: Coupled Harmonic Oscillator Vector System

**Problem**: $u'' + u = 0$, $u(0) = 1, u'(0) = 0$ on $[0, \pi]$.
Rewrite as $y = [u, v]^T$, $f(t, y) = [v, -u]^T$. Exact state at $t = \pi$ is $[-1, 0]^T$.
With `rk4(f, (0.0, math.pi), [1.0, 0.0], 100)`, the returned `res.y` has shape `(101, 2)` and `res.y[-1]` agrees with `[-1.0, 0.0]` to better than $10^{-7}$.

## Worked Example 5: Dahlquist Stability Threshold on $y' = -20 y$

With $\lambda = -20$ and $N = 10$ steps on $[0, 1]$ ($h = 0.1$, so $z = h\lambda = -2.0$):
- **Euler**: $R_1(-2) = -1$, so $y_{10} = (-1)^{10} = +1.0$ (exact boundary, no decay!).
- **RK2**: $R_2(-2) = 1 - 2 + 2 = +1$, so $y_{10} = +1.0$ (exact boundary).
- At $h = 0.125$ ($N = 8$, $z = -2.5$), Euler has $|R_1(-2.5)| = 1.5 > 1$, so $y_8 = (-1.5)^8 \approx 25.63$ (unstable explosion!).

## Worked Example 6: Finite-Time Blowup Valid-Prefix Termination

On $y' = y^2, y(0) = 1$ over $[0, 1.5]$ with $N = 150$, the exact solution blows up at $t = 1$.
Calling `rk4(lambda t, y: y * y, (0.0, 1.5), 1.0, 150)` does **not** crash or return `NaN`/`Inf` in `res.y`; instead it returns `ODEResult` with `success=False`, `termination_reason=ODETerminationReason.NON_FINITE_DERIVATIVE` (or `NON_FINITE_STATE`), and owned read-only prefix arrays `res.t` and `res.y` containing every completed finite step up to the blowup point.
