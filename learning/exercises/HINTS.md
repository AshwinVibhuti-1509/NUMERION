# NUMERION M01-R2 — Exercise Hints (Read Only If Stuck)

- **Exercise 1 (Bisection)**: Use `(fa > 0.0) == (fb > 0.0)` instead of `fa * fb > 0.0`. Compute `m = a + 0.5 * (b - a)` when `b - a` is finite, and check `m == a or m == b` *before* calling `f(m)`. For the adjacent-float stagnation test on `[1.0, nextafter(1.0, inf)]`, pass `atol=1.5e-16, rtol=0.0` so the default `rtol=1e-12` does not satisfy positional tolerance.
- **Exercise 2 (Newton)**: Cache `fx` from the previous iteration so each iteration calls `f` once and `df` once. Check `x_next == x` *before* evaluating `f(x_next)`.
- **Exercise 3 (Secant)**: Use `mf, ef = math.frexp(fx1)` (and similarly for `dx` and `denom`), then `math.ldexp((mf * mdx) / md, ef + edx - ed)` inside `try ... except OverflowError`.
- **Exercise 4 & 5 (Quadrature)**: Avoid multiplying `fx` by `0.5` or dividing `h` by `3.0` early. Stream `fx` with integer multiplicity (1 or 2 for trapezoidal; 1, 4, or 2 for Simpson) into `math.fsum`, then apply exponent-balanced `(h * S) / divisor`.
- **Exercise 6 (Errors)**: Check `ref == 0.0` first; check `math.isfinite(diff)` and `math.isfinite(rel)` to catch float64 overflow.
- **Exercise 7 (Convergence Order)**: For `hi > lo > 0`, check `hi - lo <= lo` instead of `lo >= 0.5 * hi` so subnormal rounding in `0.5 * hi` cannot misclassify the Sterbenz regime.
- **Exercise 8 (Stagnation)**: For `f(x) = 2 + sin(1e300 * (x - 1))` and `df(x) = 1e300 * cos(1e300 * (x - 1))` at `x0 = 1.0`, compare `0.5 * math.ulp(1.0)` (`~1.11e-16`) against the Newton step `2.0 / 1e300 = 2e-300`.
- **Exercise 9 (NU-D016, NU-D017 & NU-D023)**: Compute actual adjacent differences `dx = x[i] - x[i-1]` and compare the guarded ratio `abs(dx - h) / abs(h) > 1e-3` rather than `abs(dx - h) > 1e-3 * abs(h)` so subnormal rounding of `1e-3 * abs(h)` cannot mask a 0.2% distortion.
