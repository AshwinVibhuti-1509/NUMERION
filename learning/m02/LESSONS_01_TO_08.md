# NUMERION M02 Lessons 01–08

## Lesson 01 — Gaussian Elimination, Partial Pivoting, and the `PA = LU` Convention
Unpivoted Gaussian elimination fails immediately when a zero pivot occurs and loses catastrophic digits when a tiny pivot creates huge multipliers. Consider:

$$\begin{bmatrix} \varepsilon & 1 \\ 1 & 1 \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \quad \varepsilon = 10^{-16}.$$

Without pivoting, the multiplier $m_{21} = 1/\varepsilon = 10^{16}$ wipes out the lower-order bits of row 2 in IEEE-754 float64, yielding $\hat{x}_1 \approx 2.22$ instead of $1.0$. Partial pivoting selects the row $r \ge k$ maximizing $|U_{rk}|$, guarantees $|L_{ik}| \le 1$, and swaps not only rows $k$ and $r$ of $U$ but also the previously computed multipliers $L_{k, 0:k}$ and $L_{r, 0:k}$. The resulting factorization satisfies $PA = LU$, encoded compactly as `A[pivots, :] == L @ U` (the inverse permutation of SciPy's $A = P_{\text{scipy}} LU$).

## Lesson 02 — Triangular Substitution and Amortized LU Reuse
Dense LU factorization costs $\approx \frac{2}{3}n^3$ floating-point operations, whereas forward substitution ($Ly = Pb$) and backward substitution ($Ux = y$) cost only $\approx n^2$ flops each per right-hand side. When solving $AX = B$ for $k$ right-hand sides (e.g., time-stepping or multiple load vectors), factoring once and calling `lu_solve(fac, B)` reduces work from $O(kn^3)$ to $O(n^3 + kn^2)$. Moreover, processing a 2D `(n, k)` right-hand side in a single vectorized loop eliminates $k$-fold Python loop overhead.

## Lesson 03 — Residuals, Conditioning, and Forward vs. Backward Error
A small residual $r = b - A\hat{x}$ does **not** guarantee a small forward error $\|\hat{x} - x\| / \|x\|$. Instead, the normwise backward error (Rigal–Gaches / Higham):

$$\eta(\hat{x}) = \frac{\|b - A\hat{x}\|_\infty}{\|A\|_\infty \|\hat{x}\|_\infty + \|b\|_\infty}$$

measures the smallest relative perturbation $(\Delta A, \Delta b)$ such that $(A + \Delta A)\hat{x} = b + \Delta b$. Forward error is amplified by the condition number $\kappa_\infty(A) = \|A\|_\infty \|A^{-1}\|_\infty$:

$$\frac{\|\hat{x} - x\|_\infty}{\|x\|_\infty} \le \kappa_\infty(A) \frac{\|r\|_\infty}{\|b\|_\infty}.$$

For Hilbert matrices ($H_{ij} = 1/(i+j+1)$), partial-pivoting LU maintains $\eta(\hat{x}) \approx 10^{-16}$ even at $n = 12$ while $\kappa_\infty(H_{12}) \approx 4 \times 10^{16}$ causes the forward error to reach $O(1)$.

## Lesson 04 — Pivot Growth and Wilkinson's Matrix
Partial pivoting bounds multipliers by $|L_{ik}| \le 1$, which implies the entries of $U$ can at most double at each elimination step: the growth factor $\rho = \max_{i,j}|U_{ij}| / \max_{i,j}|A_{ij}|$ satisfies $\rho \le 2^{n-1}$. Wilkinson's matrix ($1$ on the diagonal and last column, $-1$ strictly below the diagonal) attains the exact worst-case bound $\rho = 2^{n-1}$ without performing any row swaps! Although rare in practice, this demonstrates why partial pivoting is not unconditionally backward-stable in the worst case.

## Lesson 05 — Classical Lagrange vs. Second-Form Barycentric Interpolation
Direct Lagrange evaluation costs $O(n^2)$ per query point and is sensitive to overflow in $\prod_{k \neq j}(x - x_k)$. By precomputing barycentric weights $w_j = \left(\prod_{k \neq j}(x_j - x_k)\right)^{-1}$ in $O(n^2)$ once, the second (true) barycentric form evaluates any query point $x \notin \{x_j\}$ in $O(n)$:

$$p(x) = \frac{\sum_{j=0}^{n-1} \frac{w_j}{x - x_j} y_j}{\sum_{j=0}^{n-1} \frac{w_j}{x - x_j}}.$$

Berrut and Trefethen (2004) popularized this formulation. Following Higham (2004), the modified Lagrange (first barycentric) formula is backward stable under the relevant assumptions, whereas the second barycentric formula implemented in NUMERION is forward stable for node sets with a small Lebesgue constant (such as Chebyshev nodes) and is not universally backward stable.

## Lesson 06 — Capacity Scaling, Overflow-Safe Weights, and Near-Node Stability
Because multiplying all $w_j$ by a common nonzero constant leaves the second barycentric form invariant, weights can be scaled freely. On $[a, b]$ with logarithmic capacity $(b-a)/4$, scaling node differences by $C = 4/(b-a)$ keeps products $O(1)$ for Chebyshev-like nodes. For large $n$ or extreme domains (e.g., $[-10^{300}, 10^{300}]$), computing $\log|w_j|$ with power-of-two coordinate scaling and a midpoint shift preserves the full $10^{616}$ IEEE-754 dynamic range. Near a node ($0 < |x - x_j| \ll 1$), multiplying numerator and denominator by $d_{\min} = \min_k |x - x_k|$ bounds $|d_{\min}/(x - x_j)| \le 1$, preventing overflow even at subnormal distances ($10^{-320}$).

## Lesson 07 — Runge's Phenomenon and Chebyshev Nodes
Interpolating $f(x) = 1/(1 + 25x^2)$ on $[-1, 1]$ with $n$ equidistant nodes diverges exponentially near the endpoints ($\max|p_n - f| > 78{,}000$ at $n = 41$) because the Lebesgue constant $\Lambda_n$ grows like $2^n / (e n \ln n)$. Switching to Chebyshev nodes $x_k = \cos\left(\frac{2k+1}{2n}\pi\right)$ reduces $\Lambda_n$ to $O(\ln n)$ and achieves spectral convergence ($\max|p_{41} - f| \approx 2.9 \times 10^{-4}$).

## Lesson 08 — Defensive Numerical Input Validation and API Contracts
NumPy's default `np.asarray(..., dtype=float)` silently coerces booleans (`True -> 1.0`), numeric strings (`"3.5" -> 3.5`), and object arrays, and silently aliases caller memory. Production-grade numerical APIs must validate types, dtypes, rectangularity, finiteness, and dimensions *before* float64 coercion, return fresh read-only result arrays to prevent aliasing bugs, and reject silent extrapolation (`allow_extrapolation=False`) unless explicitly opted in.
## Engineering Case Study (M02-R1): Extreme-Scale Binary64 Pitfalls

Independent review of M02 surfaced six subtle floating-point failure modes that illustrate why finite outputs do not guarantee mathematical validity:

1. **Reusable LU multiplier underflow (NU-D026)**: On `A = [[1e300, 0], [1e-300, 1e-300]]` (and `[[1e308, 0], [1e-15, 1e-15]]`), the multiplier `l_10` underflows to `0.0` (or a low-precision subnormal `~1e-323`). Even when the trailing Schur-complement entry is zero, storing a degraded `L` corrupts subsequent `lu_solve` calls. NUMERION rejects nonzero subdiagonal multipliers with `|m| < DBL_MIN` via `NumerionNumericalError`.
2. **Triangular substitution intermediate underflow (NU-D027)**: With `u = math.ulp(0.0)`, `U = [[u, u], [0, 1]]`, `b = [0, 0.5]`, the product `u * 0.5` underflows to `0.0` before division by `u`, yielding `[0.0, 0.5]` instead of `[-0.5, 0.5]`. Exponent-balanced `(mantissa, exponent)` row accumulation recovers the exact representable answer.
3. **Barycentric near-node term loss (NU-D028)**: Evaluating `p(1e-100)` for `nodes=[0, 1e308]`, `values=[0, 1e308]` scaled `d_min / (x - x_1)` to `1e-408 -> 0.0` before multiplying by `1e308`. Separately scaling numerator and denominator terms in binary exponent space recovers `1e-100`.
4. **Batch-query scaled-coordinate collapse (NU-D029)**: Rescaling an entire query chunk because one entry (`1e308`) overflowed `x - x_j` collapsed `1e-18` onto node `0.0` (false exact hit) and perturbed `1e-16` by ~11%. Exact node detection now runs on original unscaled coordinates, and fast-path qualification is strictly per-row.
5. **Rounded pivot-threshold boundary (NU-D030)**: Exponent balancing alone does not make mantissa multiplication exact (`(1 + 2^-52)(1 - 2^-52) = 1 - 2^-104 < 1`, which rounded up to `1.0`). Comparing exact 53-bit integer significands (`a << shift <= b * c`) resolves the boundary with zero rounding error.
6. **Temporal dtypes & NumPy error state (NU-D031)**: NumPy treats `timedelta64` as an integer subtype (`np.issubdtype`), so dtype validation must explicitly whitelist kinds `{'i', 'u', 'f'}`. Wrapping internal NumPy arithmetic in `np.errstate(all='ignore')` with explicit finiteness checks preserves caller `np.seterr(all='raise')` configurations.

## Engineering Case Study (M02-R2): Subnormal Information Loss Across Steps

Even after guarding normal-operand underflow and within-row triangular arithmetic, binary64 subnormal storage (`|x| < 2^-1022`) creates two subtler multi-step failure modes:

1. **Inexact subnormal Schur-complement products (NU-D034)**: Let `u = math.ulp(0.0) = 2^-1074`. On `A = [[1.0, 3*u], [0.5, 3*u]]`, the multiplier `m = 0.5` is exact and normal, yet the subnormal product `0.5 * 3*u = 1.5*u` rounds to `2*u` in binary64, changing the trailing pivot from `1.5*u` to `u` (50% error in the second solution component). On `A = [[1.0, 3*u], [0.5, 2*u]]`, the same rounding produces `2*u - 2*u = 0.0`, misclassifying a nonsingular matrix as singular. NUMERION checks nonzero subnormal Schur products with an exact integer-significand predicate: exact subnormal products (such as `0.5 * 2*u = u`) are preserved, while consequential inexact or zero-flushed products raise `NumerionNumericalError`.
2. **Cross-recurrence triangular intermediate loss (NU-D035)**: Exponent-balanced accumulation protects arithmetic *within* one triangular row, but each computed entry must still be stored as a binary64 float before later rows or backward substitution consume it. On `A = [[1.0, 0.0], [0.5, u]]`, `b = [u, u]` (or `[u, 2*u]`), forward substitution produces `y_1 = 0.5*u` (flushing to `0.0`) or `1.5*u` (rounding to `2*u`), which backward division by `u` amplifies into `[u, 0.0]` or `[u, 2.0]` instead of `[u, 0.5]` or `[u, 1.5]`. Similarly, in standalone `backward_substitute([[1.0, 1e308], [0.0, 2.0]], [0.0, u])`, `x_1 = 0.5*u` flushes to `0.0` before row 0 multiplies it by `1e308`. NUMERION rejects nonzero intermediate entries that underflow to `0.0` or round inexactly into binary64 subnormal storage before feeding a downstream recurrence or the backward-substitution stage of `lu_solve`/`gaussian_solve`, while preserving exact representable subnormal values and ordinary systems.

### Boundary Addendum (`M02-R3`: `NU-D037`, `NU-D038`)

- **Normal/subnormal rounding boundary (`NU-D037`)**: A mathematically subnormal product or quotient such as `(1 - 2^-53) * DBL_MIN = DBL_MIN - u/2` or `(2*DBL_MIN - u) / 2 = DBL_MIN - u/2` rounds upward onto the smallest normal number `DBL_MIN`. Extending the exactness-check boundary from `< DBL_MIN` to `<= DBL_MIN` catches these boundary-rounded intermediates while preserving exact `DBL_MIN` values.
- **Fast-path zero quotient underflow (`NU-D038`)**: When ordinary-scale rows (`1e-140`, `1e140`) produce a nonzero intermediate numerator `rhs ~ -1e-280` divided by `1e140`, the fast-path quotient underflows directly to `-0.0`. Checking `(abs_v == 0.0) & (rhs != 0.0)` routes such rows to balanced verification so silent intermediate underflow is rejected while legitimate mathematical zeros remain preserved.
