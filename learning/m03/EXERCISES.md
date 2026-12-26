# NUMERION M03 Exercises (18 Problems)

## Part A: Analytical Derivations & Convergence Theory (Exercises 1–6)

1. **Euler LTE**: Derive the local truncation error of Forward Euler on $y' = f(t, y)$ and explain why global error is $\mathcal{O}(h)$ rather than $\mathcal{O}(h^2)$.
2. **Midpoint RK2 Order Conditions**: Expand $y_n + h f(t_n + h/2, y_n + (h/2) f(t_n, y_n))$ in powers of $h$ up to $h^2$ and verify it matches $y(t_n + h)$ through $\mathcal{O}(h^2)$.
3. **Midpoint vs. Heun**: Compute one step of both Midpoint RK2 and Heun's method on $y' = y^2, y(0) = 1, h = 0.2$ and compare both against the exact solution $y(0.2) = 1.25$.
4. **RK4 Quadrature Equivalence**: Show that when $f(t, y) = g(t)$ depends only on $t$, Classical RK4 reduces identically to Simpson's $1/3$ rule on $[t_n, t_{n+1}]$.
5. **Function Evaluation Budget**: For $N = 100$ steps, how many evaluations of $f$ do `euler`, `rk2`, and `rk4` perform? If RK4 uses $N = 25$ (same 100 evaluations as Euler at $N = 100$), compare their theoretical error scaling on a smooth IVP.
6. **Higher-Order Reduction**: Convert the damped driven pendulum $\theta'' + 0.1 \theta' + \sin(\theta) = 0.2 \cos(t)$ into a first-order vector IVP suitable for `numerion.rk4`.

## Part B: Stability, Stiffness & Energy Conservation (Exercises 7–12)

7. **Euler Stability Disk**: Show algebraically that $\{z \in \mathbb{C} : |1 + z| \le 1\}$ is the closed disk of radius $1$ centered at $(-1, 0)$.
8. **Stability Without Accuracy**: Construct a 1-step Forward Euler example with $|R(z)| < 1$ whose relative error exceeds $90\%$.
9. **RK4 Negative Real Stability Bound**: Verify numerically (e.g., via `numerion.bisect` from M01!) that the negative real root of $R_4(z) - 1 = 0$ (other than $z = 0$) lies near $z^* \approx -2.7852935634$.
10. **Harmonic Oscillator Energy Growth**: Prove that for $u' = v, v' = -u$, Forward Euler satisfies $E_{n+1} = (1 + h^2) E_n$ at every single step.
11. **Stiff Step-Size Bottleneck**: For $y_1' = -y_1, y_2' = -500 y_2$ on $[0, 1]$, find the minimum integer $N$ required for Forward Euler to remain stable, and compare with the $N$ needed for $1\%$ accuracy in $y_1$ alone.
12. **Backward-Time Stability**: If $y' = -10 y$ is integrated backward from $t = 1$ to $t = 0$ ($h < 0$), what is the sign of $z = h \lambda$, and why does the solution grow rather than decay?

## Part C: API Contracts & IEEE-754 Edge Cases (Exercises 13–18)

13. **Zero-Length Interval Contract**: What does `rk4(f, (3.0, 3.0), [1.0, 2.0], 10)` return? How many times is `f` called? What happens if `n_steps=0` or `n_steps=2_000_000` (with default `max_steps=1_000_000`)?
14. **Length-1 Vector vs. Scalar Shape**: Compare `res.y.shape` for `y0 = 1.0`, `y0 = np.array(1.0)`, and `y0 = [1.0]` with `n_steps = 5`.
15. **Reused Mutable Buffer Trap**: Explain why a naive ODE solver fails when a user callback writes derivatives into a single pre-allocated global NumPy array and returns it on every call, and how `numerion.ode` prevents it.
16. **Grid Distortion Guard**: Compute the binary64 ULP at $t = 10^{16}$ and explain why `euler(f, (1e16, 1e16 + 2.0), 0.0, 4)` raises `NumerionNumericalError`.
17. **Valid-Prefix Failure Ownership**: On a 1000-step solve that fails at step 3 with `NON_FINITE_STATE`, what are `res.t.shape`, `res.steps_taken`, and `res.t.base`? Why is `res.t.base is None` important?
18. **Exponent-Balanced Update**: Explain why `rk4(lambda t, y: 1e308, (0.0, 1e-306), 0.0, 10)` succeeds with exact result `100.0` in NUMERION even though `2.0 * k2` genuinely overflows float64 (`2e308 > 1.7977e308`) in naive arithmetic.
