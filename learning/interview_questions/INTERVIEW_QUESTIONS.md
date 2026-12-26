# NUMERION M01-R1 — Technical Interview Questions & Engineering Discussion Prompts

1. **Why does NUMERION check `(fa > 0.0) == (fb > 0.0)` instead of `fa * fb > 0.0` in bisection?**
   - *Key point*: Multiplying two large values ($\sim 10^{200}$) overflows to `inf`, while multiplying two tiny values ($\sim 10^{-200}$) underflows to `0.0`, corrupting the sign test. Direct boolean sign comparison is exact and immune to overflow/underflow.
2. **Why is `COMPUTED_ZERO` not called `EXACT_ROOT`?**
   - *Key point*: `f(x) == 0.0` in IEEE-754 binary64 can occur from underflow or rounding of $f(x)$ near a root without proving that the real mathematical value $f_{\mathbb{R}}(x) = 0$.
3. **Why does Newton-Raphson classify `x_next == x` with nonzero residual as `FLOATING_POINT_STAGNATION` instead of `TOLERANCE_MET`?**
   - *Key point*: At large $|x|$, `ulp(x)` can be huge (e.g., `2.0` at $10^{16}$), so a small step `fx / dfx` can round away to `x_next == x` even when the residual is large and the iterate has not converged.
4. **Why did M01-R1 replace `0.5 * fx` and `(h / 3.0) * weighted_sum` with integer multiplicity streaming and exponent-balanced `(h * S) / divisor` (NU-D016)?**
   - *Key point*: Multiplying subnormal `u` by `0.5` or dividing subnormal `h` by `3.0` underflows to `0.0` before final scaling, even when the true mathematical result (such as `simpson(1e300, 0, 2u, 2) ≈ 9.88e-24`) is a normal number.
5. **How does `math.fsum` improve composite quadrature, and what can it *not* fix?**
   - *Key point*: Shewchuk's exact-partial-sum algorithm reduces floating-point accumulation drift in $O(1)$ memory when fed a generator, but it does not universally eliminate all rounding error, callback cancellation, or mathematical overflow.
6. **What is the role of the $C^4[a, b]$ smoothness condition in Simpson's 1/3 rule?**
   - *Key point*: $f \in C^4[a, b]$ is a **sufficient** condition guaranteeing $O(h^4)$ asymptotic error. Failure of $C^4$ smoothness often degrades the rate (e.g., $\sqrt{x}$ on $[0, 1]$ drops to $\sim O(h^{1.5})$), though it does not prove a high-order rate is impossible in every special case (e.g., piecewise-smooth integrands whose knots align with panel boundaries).
7. **Why does NUMERION reject materially distorted uniform grids (`|dx - h| > 1e-3 * |h|`) instead of continuing with the uniform-grid formula (NU-D017)?**
   - *Key point*: Composite trapezoidal and Simpson weights assume uniform spacing $h$. When local ULP coarseness (e.g., `[1e16, 1e16 + 6], n = 2`) or subnormal step rounding (`[0, 3u], n = 2`) distorts spacings by 33%–50%, uniform weights silently produce misleading wrong answers.
