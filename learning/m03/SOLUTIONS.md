# NUMERION M03 Exercise Solutions

1. **Euler LTE**: $y(t_n + h) - (y(t_n) + h y'(t_n)) = \frac{h^2}{2} y''(\xi_n) = \mathcal{O}(h^2)$. Summing $N = (t_1 - t_0)/h$ steps with Grönwall amplification gives global error $\mathcal{O}(N h^2) = \mathcal{O}(h)$.
2. **Midpoint RK2 Order**:
   $$k_2 = f\!\left(t_n + \frac{h}{2}, y_n + \frac{h}{2} f\right) = f + \frac{h}{2}(f_t + f f_y) + \mathcal{O}(h^2) = y'(t_n) + \frac{h}{2} y''(t_n) + \mathcal{O}(h^2).$$
   Thus $y_n + h k_2 = y_n + h y'(t_n) + \frac{h^2}{2} y''(t_n) + \mathcal{O}(h^3)$, matching Taylor through $\mathcal{O}(h^2)$ (order 2).
3. **Midpoint vs. Heun on $y' = y^2, y(0)=1, h=0.2$**:
   - Midpoint: $k_1 = 1$, $y_{\text{mid}} = 1.1$, $k_2 = 1.21$, $y_1 = 1 + 0.2(1.21) = \mathbf{1.242}$ (error $0.008$).
   - Heun: $k_1 = 1$, $y_{\text{pred}} = 1.2$, $k_2 = 1.44$, $y_1 = 1 + 0.1(1 + 1.44) = \mathbf{1.244}$ (error $0.006$).
4. **RK4 Quadrature**: When $f(t, y) = g(t)$, $k_1 = g(t_n)$, $k_2 = k_3 = g(t_n + h/2)$, $k_4 = g(t_{n+1})$, so
   $$y_{n+1} - y_n = \frac{h}{6}\left(g(t_n) + 4 g\!\left(t_n + \frac{h}{2}\right) + g(t_{n+1})\right),$$
   which is identically Simpson's $1/3$ rule.
5. **Evaluation Budget**: `euler`: 100 evals; `rk2`: 200 evals; `rk4`: 400 evals. At equal 100-eval budget, Euler has $h = 10^{-2}$ ($\mathcal{O}(10^{-2})$) while RK4 has $N = 25, h = 0.04$ with $h^4 = 2.56 \times 10^{-6}$ — roughly $10^3\text{–}10^4\times$ smaller error on smooth IVPs.
6. **Damped Driven Pendulum**:
   ```python
   def pendulum(t: float, y: np.ndarray) -> np.ndarray:
       return np.array([y[1], -0.1 * y[1] - math.sin(y[0]) + 0.2 * math.cos(t)])
   ```
7. **Euler Stability Disk**: $|1 + x + i y|^2 \le 1 \iff (x + 1)^2 + y^2 \le 1$, the closed disk of radius $1$ centered at $(-1, 0)$.
8. **Stability Without Accuracy**: $y' = -y, y(0) = 1, h = 1$ gives $z = -1$, $|R_1(-1)| = 0 < 1$ (stable), yet $y_1 = 0$ vs. $e^{-1} \approx 0.3679$ ($100\%$ relative error).
9. **RK4 Stability Bound**: Solving $1 + z/2 + z^2/6 + z^3/24 = 0$ on $[-3, -2]$ via `numerion.bisect` yields $z^* \approx -2.7852935634052815$.
10. **Euler Oscillator Energy**:
    $$E_{n+1} = \frac{1}{2}\big((u_n + h v_n)^2 + (v_n - h u_n)^2\big) = \frac{1}{2}\big((1 + h^2) u_n^2 + (1 + h^2) v_n^2\big) = (1 + h^2) E_n.$$
11. **Stiff Bottleneck**: Stability needs $h \le 2/500 = 0.004 \implies N \ge \mathbf{250}$ steps, whereas $1\%$ accuracy on $y_1' = -y_1$ alone needs only $N \approx 50$ steps.
12. **Backward Time**: With $h < 0$ and $\lambda = -10 < 0$, $z = h\lambda = 10 |h| > 0$. The exact solution grows exponentially backward ($y(0) = e^{10} y(1)$), so growth is physically correct, not numerical instability!
13. **Zero-Length Interval**: Returns `ODEResult` with `success=True`, `steps_taken=0`, `function_evaluations=0`, `step_size=0.0`, `termination_reason=ODETerminationReason.ZERO_LENGTH_INTERVAL`, `t.shape=(1,)`, `y.shape=(1, 2)`, and **0** calls to `f`. Both `n_steps=0` and `n_steps=2_000_000` still raise `NumerionValidationError` because validation runs before the zero-length short-circuit.
14. **Shapes**: `y0=1.0` -> `(6,)`; `y0=np.array(1.0)` -> `(6,)`; `y0=[1.0]` -> `(6, 1)`.
15. **Reused Mutable Buffer**: If a solver stores references `k1 = f(...)` without copying, the subsequent call `k2 = f(...)` overwrites `k1`'s array in place! `numerion.ode` immediately copies every returned vector into a fresh `float64` ndarray.
16. **Grid Distortion**: At $10^{16}$, binary64 ULP is $2.0$. On `[1e16, 1e16 + 2.0]`, $10^{16} + 1.0$ rounds to $10^{16}$ (or jumps by $2.0$), so adjacent grid steps collapse or exceed the $0.1\%$ distortion ceiling, triggering `NumerionNumericalError`.
17. **Prefix Ownership**: `res.t.shape == (4,)`, `res.steps_taken == 3`, `res.t.base is None`. Copying the valid prefix releases the unpopulated 1001-element preallocated array for garbage collection instead of pinning megabytes in memory.
18. **Exponent-Balanced RK4**: When `k = 1e308`, `2.0 * k` genuinely overflows IEEE-754 float64 (`2e308 > float_info.max`), so `_rk4_update_scalar` delegates to `_balanced_rk4_update_scalar`, which decomposes each term via `math.frexp`, shifts exponents by `e_max` before summing with `math.fsum`, combines `e_dt + e_max + e_w - e_6`, and reconstructs `10.0` per step (`100.0` over 10 steps on `(0.0, 1e-306)`) via `math.ldexp`.
