# NUMERION M03 Lessons (Lessons 01–11)

## Lesson 01: Initial Value Problems (IVPs) and Well-Posedness

A first-order initial value problem (IVP) seeks a differentiable function $y: [t_0, t_1] \to \mathbb{R}^d$ satisfying

$$y'(t) = f(t, y(t)), \qquad y(t_0) = y_0.$$

By the **Picard–Lindelöf theorem**, if $f(t, y)$ is continuous in $t$ and Lipschitz continuous in $y$ with constant $L$ on a neighborhood of $(t_0, y_0)$, then a unique local solution exists. Sensitivity to initial perturbations scales at most like $e^{L |t - t_0|}$ (Grönwall's inequality). Even smooth nonlinear IVPs such as $y' = y^2, y(0) = 1$ have only local existence ($y(t) = (1 - t)^{-1}$ blows up at $t = 1$), which motivates clean non-finite termination in numerical solvers.

## Lesson 02: Forward Euler Method

Replacing $y'(t_n)$ with the forward difference $(y(t_{n+1}) - y(t_n)) / h$ gives **Forward Euler**:

$$y_{n+1} = y_n + h f(t_n, y_n), \qquad t_{n+1} = t_n + h.$$

It requires **1 function evaluation per step** ($N$ total evaluations for $N$ steps). Geometrically, Euler follows the tangent line at $(t_n, y_n)$ across the entire step $h$.

## Lesson 03: Local vs. Global Truncation Error

Expanding the exact solution via Taylor's theorem gives

$$y(t_n + h) = y(t_n) + h y'(t_n) + \frac{h^2}{2} y''(\xi_n).$$

- **Local truncation error (LTE)** of one Euler step is $\mathcal{O}(h^2)$ (or $\mathcal{O}(h)$ when divided by $h$).
- Over $N = (t_1 - t_0) / h$ steps, errors accumulate across $N \propto h^{-1}$ steps, yielding **global truncation error** $\mathcal{O}(h)$ — so Forward Euler is **order 1**.
- In general, an explicit $p$-th order method has per-step local error $\mathcal{O}(h^{p+1})$ and global error $\mathcal{O}(h^p)$ on smooth IVPs.

## Lesson 04: Explicit Midpoint Method (RK2) vs. Heun's Method

NUMERION's `rk2` implements the **explicit midpoint method** (a 2-stage, order-2 Runge–Kutta method):

$$k_1 = f(t_n, y_n), \qquad k_2 = f\!\left(t_n + \frac{h}{2},\, y_n + \frac{h}{2} k_1\right), \qquad y_{n+1} = y_n + h k_2.$$

Its Butcher tableau has $c = [0, 1/2]^T$, $a_{21} = 1/2$, $b = [0, 1]^T$. Unlike **Heun's method** ($c = [0, 1]^T, b = [1/2, 1/2]^T$), midpoint RK2 evaluates the second stage at the interval midpoint $t_n + h/2$. Both methods have identical order 2 and identical stability polynomial $R(z) = 1 + z + z^2 / 2$, and both agree on linear IVPs, but they produce **distinct trajectories on nonlinear IVPs** such as $y' = t^2 + y^2$.

## Lesson 05: Classical 4-Stage Runge–Kutta (RK4)

NUMERION's `rk4` implements the **classical 4-stage, order-4 Runge–Kutta method**:

$$k_1 = f(t_n, y_n), \qquad k_2 = f\!\left(t_n + \frac{h}{2},\, y_n + \frac{h}{2} k_1\right),$$
$$k_3 = f\!\left(t_n + \frac{h}{2},\, y_n + \frac{h}{2} k_2\right), \qquad k_4 = f(t_n + h,\, y_n + h k_3),$$
$$y_{n+1} = y_n + \frac{h}{6}(k_1 + 2 k_2 + 2 k_3 + k_4).$$

It requires **4 function evaluations per step** ($4N$ total), integrates purely time-dependent polynomials of degree $\le 3$ exactly (reducing to Simpson's rule), and reduces global error by a factor of $16$ whenever $h$ is halved.

## Lesson 06: Systems of ODEs and Reducing Higher-Order Equations

Any $m$-th order scalar ODE $u^{(m)} = g(t, u, u', \dots, u^{(m-1)})$ converts to a first-order system of dimension $d = m$ by setting $y = [u, u', \dots, u^{(m-1)}]^T$. For example, the simple harmonic oscillator $u'' + u = 0$ becomes

$$y_0' = y_1, \qquad y_1' = -y_0, \qquad y(0) = [u(0), u'(0)]^T.$$

In NUMERION, scalar IVPs use `y.shape == (m,)` while all vector IVPs (including length-1 vectors `[y0]`) preserve 2D shape `y.shape == (m, d)` so downstream code never suffers silent dimension collapse.

## Lesson 07: Dahlquist Test Equation and Absolute Stability

Applying a Runge–Kutta method to the scalar linear test equation $y' = \lambda y$ with $z = h\lambda \in \mathbb{C}$ produces $y_{n+1} = R(z) y_n$, where the **stability polynomial** is:

- **Euler**: $R_1(z) = 1 + z$ (negative real interval $[-2, 0]$).
- **Midpoint RK2**: $R_2(z) = 1 + z + \frac{1}{2} z^2$ (negative real interval $[-2, 0]$).
- **Classical RK4**: $R_4(z) = 1 + z + \frac{1}{2} z^2 + \frac{1}{6} z^3 + \frac{1}{24} z^4$ (negative real interval $[z^*, 0]$ with $z^* \approx -2.7852935634$).

The **region of absolute stability** is $\{z \in \mathbb{C} : |R(z)| \le 1\}$. Crucially, **stability does not imply accuracy**: for Euler on $y' = -y$ with $h = 1$ ($z = -1$), $|R_1(-1)| = 0 \le 1$ is completely stable yet gives $y_1 = 0$ versus the true $e^{-1} \approx 0.3679$.

## Lesson 08: Stiffness and Step-Size Restrictions

A system is **stiff** when eigenvalues $\lambda_i$ of the Jacobian $\partial f / \partial y$ span widely separated negative time scales (e.g., $\lambda_1 = -1, \lambda_2 = -1000$). Even after the fast transient $e^{-1000 t}$ has decayed to near zero, an explicit solver must still keep $|h \lambda_{\max}|$ inside the stability region ($h \le 2/1000$ for Euler/RK2, $h \le 2.785/1000$ for RK4), or rounding perturbations in the fast mode blow up exponentially. Solving stiff systems efficiently requires implicit methods (out of scope for M03).

## Lesson 09: Non-Symplectic Energy Drift on Conservative Systems

On the harmonic oscillator $u' = v, v' = -u$, the eigenvalues are purely imaginary ($\lambda = \pm i$, so $z = \pm i h$ lies on the imaginary axis):

- **Euler** has $|1 \pm i h| = \sqrt{1 + h^2} > 1$ for all $h > 0$: energy grows monotonically and trajectories spiral outward.
- **Midpoint RK2** has $|1 \pm i h - h^2/2| = \sqrt{1 + h^4/4} > 1$: slight energy growth ($\mathcal{O}(h^3)$ per unit time).
- **Classical RK4** has $|R_4(\pm i h)| = \sqrt{1 - h^6/72 + h^8/576} < 1$ for small $h$: slight numerical damping.

None of the explicit Runge–Kutta methods is symplectic; long-time Hamiltonian preservation requires geometric/symplectic integrators.

## Lesson 10: IEEE-754 Time Grids, Callback Isolation, and Exponent-Balanced Updates

Textbook pseudocode `t += h` and `y + (h/6)*(k1 + 2*k2 + 2*k3 + k4)` breaks silently under extreme IEEE-754 scales:

1. **Grid distortion**: On `[1e16, 1e16 + 2.0]` with `n_steps = 4`, binary64 spacing at $10^{16}$ is $2.0$, so adjacent grid points collapse or distort by $> 100\%$. NUMERION validates actual step intervals `dt[i] = t[i+1] - t[i]` and interior midpoints `t_mid[i]` against a $0.1\%$ relative distortion ceiling and raises `NumerionNumericalError` rather than integrating on a corrupt grid.
2. **Symmetric wide spans**: On `(-1e308, 1e308)`, `t1 - t0` overflows float64, yet `h_nom = t1/N - t0/N` and affine interpolation `(1 - alpha)*t0 + alpha*t1` remain completely finite.
3. **Exponent-balanced updates**: When `dt = 1e-307` and `k = 1e308`, naive `dt * k` or `2*k` can underflow/overflow intermediate products even though the mathematical update is $\mathcal{O}(1)$. NUMERION falls back to `math.frexp`/`math.ldexp` exponent-space arithmetic and guards against silent subnormal/zero underflow of consumed intermediate states.
4. **Callback isolation**: Vector callbacks receive fresh read-only state snapshots and their returned derivatives are copied immediately, preventing silent trajectory corruption if a user callback mutates `y` or reuses a single output buffer.

## Lesson 11: M03-R1 Arithmetic Integrity Case Studies (NU-D039, NU-D040, NU-D041)

Three subtle IEEE-754 defects uncovered during independent supervisory review of M03 illustrate why defensive numerical engineering must go beyond naive overflow/NaN checks:

1. **False Exact-Zero Cancellation (`NU-D039`)**: When $y = -a$ and $dt \cdot k = a(1 - \varepsilon^2)$ with $a = 2^{-970}, \varepsilon = 2^{-52}$, the rounded product $dt \cdot k$ rounds to $+a$, so naive $y + (dt \cdot k)$ cancels to exact `0.0` instead of the true mathematical value $-a \varepsilon^2 = -2^{-1074} = -\mathrm{ulp}(0.0)$. If the next stage multiplies $y$ by $10^{308}$, false `0.0` corrupts a macroscopic trajectory. NUMERION M03-R1 evaluates near-cancelling linear updates in exact integer-mantissa exponent space, recovering exact representable subnormals or raising `NumerionNumericalError` when an unrepresentable subnormal intermediate is consumed.
2. **RK4 Weighted Cancellation & Original-Slope Validation (`NU-D040`)**: On $f(t, y) = 10^{100}(1 - 2t) + 1$ over $[0, 1]$, $k_1 = 10^{100} + 1$, $k_2 = k_3 = 1$, and $k_4 = -10^{100} + 1$. Naive left-to-right `k1 + 2*k2 + 2*k3 + k4` absorbs `2*k2 + 2*k3` into $10^{100}$ before $k_4$ cancels $k_1$, returning `0.0` instead of `2/3`. Using `math.fsum` recovers `2/3` without re-evaluating `f`. Equally important, when `y` and the RK4 update cancel near `DBL_MIN`, exact validation must use the original slopes `(k1, k2, k3, k4)` — not a pre-rounded scalar sum — so inexact subnormal residues like `-u/6` are rejected cleanly.
3. **Wider-Type Conversion & Distinct Endpoint Collapse (`NU-D041`)**: Converting a nonzero `np.longdouble("1e-400")` or `Fraction(1, 10**400)` directly via `float(x)` silently underflows to `0.0`, and converting distinct integer endpoints `(2**53, 2**53 + 1)` silently collapses them to the same float64 coordinate, falsely triggering `ZERO_LENGTH_INTERVAL`. M03-R1 rejects silent nonzero-to-zero / inexact-subnormal wider-type conversions and rejects distinct-endpoint collapse with `NumerionNumericalError` before invoking `f`.
