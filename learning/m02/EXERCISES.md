# NUMERION M02 Independent Exercises (14 Problems)

Solve every exercise below using **only Python and NumPy** (do **not** import `numerion`, `numpy.linalg`, or `scipy`).

1. **Pivot Failure Reproduction**: Implement unpivoted Gaussian elimination for $2\times 2$ systems and measure the relative forward error on $\begin{bmatrix} 10^{-16} & 1 \\ 1 & 1 \end{bmatrix} x = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$.
2. **Late `L` Row Swap Bug**: Construct a $4\times 4$ matrix that requires row swaps at both $k=0$ and $k=1$. Demonstrate that omitting the `L[k, :k]` swap breaks $A[\text{pivots}, :] = LU$.
3. **Explicit Partial-Pivoting LU**: Write a standalone `my_lu(A)` returning `(pivots, L, U)` with deterministic tie-breaking (first maximum index) and verify $\|A[\text{pivots}, :] - LU\|_\infty$.
4. **Forward & Backward Substitution (2D RHS)**: Implement `my_forward(L, B)` and `my_backward(U, B)` supporting both `(n,)` and `(n, k)` right-hand sides without calling `np.linalg.solve`.
5. **LU Reuse Speedup**: Time 10 fresh factorizations vs. 1 factorization + 10 triangular solves for $n = 80$, and compare the observed speedup against the theoretical $O(n^3)$ vs. $O(n^2)$ ratio.
6. **Overflow-Safe Normwise Backward Error**: Compute $\eta(\hat{x}) = \|b - A\hat{x}\|_\infty / (\|A\|_\infty \|\hat{x}\|_\infty + \|b\|_\infty)$ using `math.frexp`/`math.ldexp` so $A = \operatorname{diag}(10^{308}, 10^{-308})$, $\hat{x} = [10^{-308}, 10^{308}]$, $b = [2, 2]$ returns `0.0` instead of `NaN` or `OverflowError`.
7. **Hilbert Conditioning Study**: For Hilbert matrices $H_n$ ($n = 4, 6, 8, 10$), compute the exact solution in `fractions.Fraction`, solve in float64, and compare forward error against backward error.
8. **Wilkinson Pivot Growth**: Construct the $n\times n$ Wilkinson matrix for $n = 8, 16, 32$ and verify that $\max|U_{ij}| / \max|A_{ij}| = 2^{n-1}$.
9. **Extreme-Scale Multiplier Underflow**: Analyze what happens during elimination on $A = \begin{bmatrix} 10^{300} & 10^{300} \\ 10^{-300} & 2\times 10^{-300} \end{bmatrix}$ and write a guard that detects consequential multiplier underflow.
10. **Barycentric Weights via Capacity Scaling**: Implement $w_j$ computation using $C = 4/(b-a)$ and compare against unscaled weights for $n = 60$ Chebyshev nodes on $[-10, 10]$.
11. **Midpoint-Shifted Log-Sign Weights**: Implement overflow-safe log-sign barycentric weights and verify that all weights remain finite and non-zero for $n = 200$ equidistant nodes on $[-1, 1]$.
12. **Near-Node Evaluation Stability**: Evaluate $p(x)$ at $x = x_j + 10^{-320}$ using naive $w_j/(x - x_j)$ vs. $d_{\min}$-scaled $w_j \cdot (d_{\min}/(x - x_j))$ and explain the difference.
13. **Runge Phenomenon Quantification**: Compare $\max_{x \in [-0.98, 0.98]} |p_n(x) - (1 + 25x^2)^{-1}|$ for equidistant vs. Chebyshev nodes at $n = 5, 11, 21, 41$.
14. **Pre-Coercion Input Validator**: Write a validator rejecting `bool` arrays, `complex` arrays, string arrays, `object` arrays, and ragged nested lists before converting valid numeric inputs to fresh `float64` arrays.
