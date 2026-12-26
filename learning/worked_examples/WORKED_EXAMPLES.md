# NUMERION M01-R2 — Worked Examples & Real Debugging Case Study

## Worked Example 1: Manual Iteration Tables for $\sqrt{2}$ ($f(x) = x^2 - 2$)

### 1A. Bisection on $[1, 2]$
| Iter $k$ | $a$ | $b$ | $m_k$ | $f(m_k)$ | Enclosure $\max(m_k - a, b - m_k)$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.000000 | 2.000000 | 1.500000 | $+0.250000$ | 0.500000 |
| 2 | 1.000000 | 1.500000 | 1.250000 | $-0.437500$ | 0.250000 |
| 3 | 1.250000 | 1.500000 | 1.375000 | $-0.109375$ | 0.125000 |
| 4 | 1.375000 | 1.500000 | 1.437500 | $+0.066406$ | 0.062500 |
| 5 | 1.375000 | 1.437500 | 1.406250 | $-0.022461$ | 0.031250 |

### 1B. Newton-Raphson from $x_0 = 1.5$ ($f'(x) = 2x$)
| Iter $k$ | $x_k$ | $f(x_k)$ | $|x_k - x_{k-1}|$ | $|x_k - \sqrt{2}|$ |
|---:|---:|---:|---:|---:|
| 0 | 1.500000000000000 | $+2.500\times 10^{-1}$ | — | $8.58\times 10^{-2}$ |
| 1 | 1.416666666666667 | $+6.944\times 10^{-3}$ | $8.33\times 10^{-2}$ | $2.45\times 10^{-3}$ |
| 2 | 1.414215686274510 | $+6.007\times 10^{-6}$ | $2.45\times 10^{-3}$ | $2.12\times 10^{-6}$ |
| 3 | 1.414213562374690 | $+4.511\times 10^{-12}$ | $2.12\times 10^{-6}$ | $1.59\times 10^{-12}$ |
| 4 | 1.414213562373095 | $-4.441\times 10^{-16}$ | $1.59\times 10^{-12}$ | $\approx 2.2\times 10^{-16}$ |

### 1C. Secant from $x_0 = 1.0, x_1 = 2.0$
| Iter $k$ | $x_k$ | $f(x_k)$ | $|x_k - x_{k-1}|$ | $|x_k - \sqrt{2}|$ |
|---:|---:|---:|---:|---:|
| 0 | 1.000000000000000 | $-1.000000$ | — | $4.14\times 10^{-1}$ |
| 0 | 2.000000000000000 | $+2.000000$ | — | $5.86\times 10^{-1}$ |
| 1 | 1.333333333333333 | $-2.222\times 10^{-1}$ | $6.67\times 10^{-1}$ | $8.09\times 10^{-2}$ |
| 2 | 1.400000000000000 | $-4.000\times 10^{-2}$ | $6.67\times 10^{-2}$ | $1.42\times 10^{-2}$ |
| 3 | 1.414634146341463 | $+1.190\times 10^{-3}$ | $1.46\times 10^{-2}$ | $4.21\times 10^{-4}$ |
| 4 | 1.414211438474870 | $-6.007\times 10^{-6}$ | $4.23\times 10^{-4}$ | $2.12\times 10^{-6}$ |
| 5 | 1.414213562057320 | $-8.931\times 10^{-10}$ | $2.12\times 10^{-6}$ | $3.16\times 10^{-10}$ |

---

## Case Study: Debugging Real Production Defects NU-D016, NU-D017 & NU-D023

### NU-D016 — Avoidable Intermediate Underflow in Quadrature
- **Symptom**: In initial M01, `trapezoidal(lambda x: u, 0.0, 1.0, 1)` returned `0.0` instead of `u = math.ulp(0.0)`, and `simpson(lambda x: 1e300, 0.0, 2*u, 2)` returned `0.0` instead of `9.881312916824931e-24` (a completely normal number!).
- **Root Cause**: Computing `0.5 * fx` underflowed `0.5 * u` to `0.0` before summation, and computing `(h / 3.0) * weighted_sum` underflowed `u / 3.0` to `0.0` before multiplying by `6e300`.
- **Fix**: Stream integer multiplicities (`(1, 2, ..., 2, 1)` for trapezoidal; `(1, 4, 2, ..., 4, 1)` for Simpson) into `math.fsum` and apply binary exponent balancing (`frexp`/`ldexp`) to compute `(h * weighted_sum) / divisor`. Result: all four counterexamples recover exact values with zero $O(n)$ memory overhead.

### NU-D017 — Silent Misleading Output on Materially Distorted Grids
- **Symptom**: On `[1e16, 1e16 + 6], n = 2` with $f(x) = x - 10^{16}$ (exact integral `18`), M01 only checked strict monotonicity (`1e16 < 1e16 + 4 < 1e16 + 6`). Because `ulp(1e16) = 2.0`, the subintervals had widths `4` and `2` instead of `(3, 3)`, causing trapezoidal to return `21` and Simpson to return `22`. Similarly, on `[0, 3u], n = 2`, nominal `h` rounded to `2u`, distorting `n * h = 4u` vs `3u`.
- **Fix**: Validate both nominal step consistency (`n * h` vs `span`) and every actual subinterval spacing (`dx` vs `h`), rejecting materially distorted grids with `NumerionNumericalError` while keeping exact dyadic subnormal grids (`[0, 2u], n = 2`) and ordinary grids unaffected.

### NU-D023 — Relative-Tolerance Rounding Inside Validation Code
- **Symptom**: In M01-R1, the distortion guard wrote `abs(dx - h) > 0.001 * abs(h)`. On `[0, 1001*u], n = 2` with `f(x) = 1e300`, the nominal step is `h = 500*u` and the second subinterval has width `dx = 501*u`, so the actual relative distortion is `1/500 = 0.002` (twice the `0.001` limit). Yet in binary64, `0.001 * (500*u)` rounds up to `1*u`, making `u > u` evaluate to `False`!
- **Lesson**: Relative tolerances can themselves suffer floating-point rounding or underflow when multiplied by a tiny magnitude. Numerically robust comparison design matters even inside validation guards: comparing the guarded relative ratio `abs(actual - reference) / abs(reference) > rtol` (after verifying finiteness and identical signs) evaluates `u / (500*u) == 0.002 > 0.001` accurately in normal precision without subnormal tolerance distortion.
