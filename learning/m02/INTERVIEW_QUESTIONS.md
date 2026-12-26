# NUMERION M02 Technical Interview & Viva Questions

1. **Why is $PA = LU$ preferred over storing an explicit permutation matrix $P$?**
   Storing $P$ as a 1D integer vector `pivots` uses $O(n)$ memory instead of $O(n^2)$ and applies $Pb$ in $O(n)$ via `b[pivots]` instead of $O(n^2)$ matrix-vector multiplication.
2. **How does NUMERION's `pivots` convention differ from `scipy.linalg.lu`?**
   NUMERION uses $PA = LU$ (`A[pivots, :] == L @ U`, `Pb = b[pivots]`), whereas SciPy returns $A = P_{\text{scipy}} LU$, so $P_{\text{numerion}} = P_{\text{scipy}}^T$.
3. **Why must previously computed columns `L[k, :k]` be swapped during partial pivoting at step $k$?**
   Row swaps act from the left on the entire history of elimination; swapping `L[k, :k]` and `L[r, :k]` ensures the multipliers already recorded for rows $k$ and $r$ stay aligned with the permuted rows of $A$.
4. **Can a linear system have a tiny residual $r = b - A\hat{x}$ yet a completely wrong solution $\hat{x}$?**
   Yes. When $\kappa(A)$ is large (e.g. Hilbert $n=12$, $\kappa_\infty \approx 4\times 10^{16}$), backward error can be $O(10^{-16})$ while forward error is $O(\kappa(A) \cdot u) \sim O(1)$.
5. **Why does `lu_factor` default to `singular_tol = 0.0` rather than a fixed threshold like `1e-12`?**
   A fixed absolute threshold would falsely reject well-conditioned scaled matrices such as $10^{-100} I$. Relative scaling against $\|A\|_\infty$ with `singular_tol=0.0` rejects only exact zero pivots by default while exposing a scale-aware `near_singular` flag.
6. **What is the worst-case pivot growth factor of Gaussian elimination with partial pivoting?**
   $2^{n-1}$, attained by Wilkinson's matrix.
7. **Why do we reject `LUFactorization` tampering in $O(n^2)$ instead of checking `A[pivots] == L @ U`?**
   Checking `L @ U` costs $O(n^3)$, which would defeat the entire $O(n^2)$ cost advantage of reusing an LU factorization. Structural checks (shapes, triangularity, unit diagonal of $L$, valid permutation) cost only $O(n^2)$.
8. **Why is the second barycentric form preferred over the monomial Vandermonde system?**
   Solving a Vandermonde system is notoriously ill-conditioned ($O(n^3)$ cost and exponential condition growth), whereas second-form barycentric interpolation evaluates in $O(n)$ with strong numerical stability (Higham 2004).
9. **Why is `BarycentricInterpolator` invariant to multiplying all weights by a positive scalar?**
   Any common factor $\alpha > 0$ appears in both numerator $\sum \frac{\alpha w_j}{x-x_j} y_j$ and denominator $\sum \frac{\alpha w_j}{x-x_j}$ and cancels identically.
10. **How does NUMERION prevent overflow when evaluating a barycentric interpolant at $x = x_j + 10^{-320}$?**
    By factoring out $d_{\min} = \min_k |x - x_k|$ so every term uses $d_{\min}/(x - x_k) \in [-1, 1]$.
11. **Why is polynomial extrapolation disabled by default (`allow_extrapolation=False`)?**
    High-degree interpolating polynomials can oscillate wildly outside $[\min x_j, \max x_j]$, so silent extrapolation is a frequent source of unflagged numerical bugs.
12. **Why must input validation happen before `np.asarray(..., dtype=np.float64)`?**
    `np.asarray` silently coerces booleans, strings, and object arrays and may return a view aliasing caller memory.
