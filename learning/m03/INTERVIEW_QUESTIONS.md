# NUMERION M03 Technical Interview Questions

## Q1: Why is Forward Euler globally $\mathcal{O}(h)$ when its single-step Taylor error is $\mathcal{O}(h^2)$?
**Model Answer**: A single step introduces a local truncation error of $\frac{h^2}{2} y''(\xi_n) = \mathcal{O}(h^2)$. Integrating over a fixed interval $[t_0, t_1]$ requires $N = (t_1 - t_0)/h$ steps. Accumulating $N$ errors of size $\mathcal{O}(h^2)$ with Lipschitz amplification bounded by $e^{L(t_1 - t_0)}$ yields a global error of $\mathcal{O}(N h^2) = \mathcal{O}(h)$.

## Q2: How do Explicit Midpoint RK2 and Heun's method differ if both are 2-stage, order-2 Runge–Kutta methods?
**Model Answer**: They share the same order (2) and the same linear stability polynomial $R(z) = 1 + z + z^2/2$, so they agree on linear IVPs. However, their Butcher tableaus differ: Midpoint RK2 evaluates stage 2 at $(t_n + h/2, y_n + (h/2)k_1)$ with weight $b = [0, 1]$, whereas Heun's method evaluates stage 2 at $(t_n + h, y_n + h k_1)$ with weight $b = [1/2, 1/2]$. On nonlinear IVPs (e.g., $y' = t^2 + y^2$), they yield different trajectories and different leading $\mathcal{O}(h^3)$ local error terms.

## Q3: Does absolute stability imply an accurate ODE solution? Give a counterexample.
**Model Answer**: No. Absolute stability only guarantees that perturbations do not grow ($|R(h\lambda)| \le 1$). For Forward Euler on $y' = -y, y(0) = 1$ with $h = 1$, $z = -1$ gives $R_1(-1) = 0$ (maximally damped/stable), yet $y_1 = 0$ has $100\%$ relative error compared to $e^{-1} \approx 0.3679$.

## Q4: Why do explicit Runge–Kutta methods struggle on stiff ODEs?
**Model Answer**: Every explicit $s$-stage RK method has a polynomial stability function $R(z)$ of degree $\le s$, so $|R(z)| \to \infty$ as $|z| \to \infty$ and its stability region is **bounded**. On a stiff problem with fast negative eigenvalue $\lambda_{\text{fast}} \ll -1$, keeping $h\lambda_{\text{fast}}$ inside the bounded stability region forces tiny $h \propto 1/|\lambda_{\text{fast}}|$ even after the fast component has vanished and accuracy only requires a much larger step. Implicit methods (e.g., Backward Euler, BDF, Radau) have rational stability functions that can be A-stable (covering the entire left half-plane).

## Q5: Why does Forward Euler cause a harmonic oscillator's energy to grow monotonically?
**Model Answer**: The harmonic oscillator $u' = v, v' = -u$ has purely imaginary eigenvalues $\lambda = \pm i$. Forward Euler maps $z = \pm i h$ to amplification factor $|1 \pm i h| = \sqrt{1 + h^2} > 1$, so $E_{n+1} = (1 + h^2) E_n$ strictly increases every step. Even RK2 and RK4 drift in energy because no explicit RK method is symplectic.

## Q6: Why shouldn't an ODE solver compute time steps via repeated `t += h`?
**Model Answer**: Repeated addition `t += h` accumulates floating-point rounding drift proportional to $N \cdot \text{ulp}(t)$, causing the final point $t_N$ to miss $t_1$ and potentially collapse steps when $h \lesssim \text{ulp}(t)$. Computing affine grid points `(1 - alpha)*t0 + alpha*t1` with exact endpoints `t0, t1` and explicitly validating `dt[i] = t[i+1] - t[i]` prevents drift and catches unresolvable grids before integration begins.

## Q7: What subtle bug happens when a user's ODE callback reuses a single mutable NumPy array for its return value?
**Model Answer**: Multi-stage methods like RK4 hold `k1`, `k2`, `k3`, `k4` simultaneously. If the solver stores the returned reference without copying, evaluating `k2` overwrites `k1`'s buffer in place, silently turning the RK4 weighted sum into $6 k_4 / 6 = k_4$. Copying the validated derivative into a fresh `float64` array eliminates this aliasing bug.

## Q8: Why should a failed ODE run return an owned copy of its valid prefix rather than a slice view?
**Model Answer**: A NumPy slice `y_hist[:k+1]` is a view holding a reference to the entire preallocated `(N+1, d)` buffer. If `N = 1_000_000` and the ODE blows up at step 5, returning a view pins tens of megabytes in memory indefinitely; returning `.copy()` releases the unused buffer immediately.
