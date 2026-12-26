# NUMERION M02 Worked Solutions (Standalone Python/NumPy)

> Note: Keep this file separate while working through `EXERCISES.md`.

### Solution 1 — Pivot Failure Reproduction
In float64 with $\varepsilon = 10^{-16}$, $1 - 10^{16} = -10^{16}$ and $2 - 10^{16} = -10^{16}$, so $\hat{x}_2 = 1.0$ and $\hat{x}_1 = (1 - \hat{x}_2)/\varepsilon = 0.0$ (or $2.22$ if $\hat{x}_2$ differs by 1 ulp), giving $\ge 100\%$ forward error. Swapping rows first yields multiplier $m = 10^{-16}$, $u_{22} = 1$, $\hat{x}_2 = 1$, $\hat{x}_1 = 1$.

### Solution 2 — Late `L` Row Swap Bug
Take $A = [[0, 1, 2, 3], [2, 1, 0, 1], [1, 0.5, 5, 2], [0.5, 4, 1, 1]]$. At $k=0$, row 1 swaps with row 0; at $k=1$, row 3 swaps with row 1. If $L_{1,0}$ and $L_{3,0}$ are not swapped, $(LU)_{1,0}$ applies the wrong multiplier to row 0 of $U$, producing $\|A[\text{pivots}] - LU\|_\infty > 0$.

### Solution 3 — Explicit Partial-Pivoting LU
```python
import numpy as np

def my_lu(A: np.ndarray):
    n = A.shape[0]
    U = np.array(A, dtype=np.float64, copy=True)
    L = np.eye(n, dtype=np.float64)
    p = np.arange(n, dtype=np.int64)
    for k in range(n):
        r = k + int(np.argmax(np.abs(U[k:, k])))
        if r != k:
            U[[k, r]] = U[[r, k]]
            if k > 0:
                L[[k, r], :k] = L[[r, k], :k]
            p[[k, r]] = p[[r, k]]
        if k + 1 < n:
            m = U[k + 1 :, k] / U[k, k]
            L[k + 1 :, k] = m
            U[k + 1 :, k] = 0.0
            U[k + 1 :, k + 1 :] -= np.outer(m, U[k, k + 1 :])
    return p, L, U
```

### Solution 4 — Forward & Backward Substitution (2D RHS)
```python
def my_forward(L: np.ndarray, B: np.ndarray) -> np.ndarray:
    n = L.shape[0]
    Y = np.zeros_like(B, dtype=np.float64)
    for i in range(n):
        rhs = B[i] if i == 0 else B[i] - L[i, :i] @ Y[:i]
        Y[i] = rhs / L[i, i]
    return Y

def my_backward(U: np.ndarray, B: np.ndarray) -> np.ndarray:
    n = U.shape[0]
    X = np.zeros_like(B, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        rhs = B[i] if i == n - 1 else B[i] - U[i, i + 1 :] @ X[i + 1 :]
        X[i] = rhs / U[i, i]
    return X
```

### Solution 5 — LU Reuse Speedup
At $n = 80$, one factorization costs $\sim \frac{2}{3} 80^3 \approx 3.4 \times 10^5$ flops while one solve costs $\sim 2 \cdot 80^2 \approx 1.3 \times 10^4$ flops; factoring once for 10 RHS avoids 9 redundant $O(n^3)$ factorizations, typically yielding $5\times$–$9\times$ wall-clock speedup (and even higher when using a single 2D RHS call).

### Solution 6 — Overflow-Safe Normwise Backward Error
Decompose $\|A\|_\infty = m_A 2^{e_A}$, $\|\hat{x}\|_\infty = m_x 2^{e_x}$, $\|b\|_\infty = m_b 2^{e_b}$, $\|r\|_\infty = m_r 2^{e_r}$ with `math.frexp`. Combine $e_{\max} = \max(e_A + e_x, e_b)$, form scaled denominator $\tilde{d} = \operatorname{ldexp}(m_A m_x, e_A + e_x - e_{\max}) + \operatorname{ldexp}(m_b, e_b - e_{\max})$, and return $\operatorname{ldexp}(m_r / \tilde{d}, e_r - e_{\max})$. On $\operatorname{diag}(10^{308}, 10^{-308})$, $e_{\max} \approx 2046$ and $e_r = 1$, cleanly underflowing to `0.0`.

### Solution 7 — Hilbert Conditioning Study
Across $n = 4, 6, 8, 10$, $\eta(\hat{x})$ stays $\le 10^{-16}$ while forward relative error grows from $\sim 2\times 10^{-13}$ ($n=4$) to $\sim 1.5\times 10^{-4}$ ($n=10$), closely tracking $\kappa_\infty(H_n) \cdot u$.

### Solution 8 — Wilkinson Pivot Growth
Each elimination step adds row $k$ to all rows $i > k$, doubling the entries in column $n-1$. After $n-1$ steps, $U_{n-1, n-1} = 2^{n-1}$, so $\rho = 2^{n-1}$ exactly (128 for $n=8$, 32,768 for $n=16$, $2.147 \times 10^9$ for $n=32$).

### Solution 9 — Extreme-Scale Multiplier Underflow
The exact multiplier is $10^{-600}$, which underflows to `0.0` in float64. Checking `e_sub - e_piv + e_ukm >= e_uim - 53` yields $(-997) - (997) + 997 = -997 \ge -996 - 53 = -1049$, immediately flagging consequential accuracy loss instead of silently leaving $U_{1,1} = 2\times 10^{-300}$.

### Solution 10 — Capacity Scaling
On $[-10, 10]$, $C = 4/20 = 0.2$ keeps $|w_j|$ near $O(1)$ for Chebyshev nodes, whereas unscaled products grow/decay exponentially with $(b-a)^n$.

### Solution 11 — Midpoint-Shifted Log-Sign Weights
Shifting $\log|w_j|$ by $\frac{1}{2}(\max \log|w| + \min \log|w|)$ centers exponents around $0$, utilizing both $[10^{-308}, 1]$ and $[1, 10^{308}]$ (total span $\sim 10^{616}$). For $n=200$ equidistant nodes, $\max|w|/\min|w| \sim 2^{200} \approx 1.6 \times 10^{60}$, easily staying finite and non-zero.

### Solution 12 — Near-Node Evaluation Stability
Direct `w[j] / (x - x_j)` overflows at $|x - x_j| = 10^{-320}$ (`inf / inf -> NaN`). Multiplying numerator and denominator by $d_{\min} = \min_k |x - x_k| = 10^{-320}$ yields $d_{\min}/(x - x_j) = 1.0$ at the nearest node and $\approx 0$ elsewhere, returning $y_j$ accurately with zero overflow.

### Solution 13 — Runge Phenomenon Quantification
Equidistant max errors on $[-0.98, 0.98]$ diverge: $0.438$ ($n=5$), $1.916$ ($n=11$), $59.82$ ($n=21$), $78{,}689$ ($n=41$). Chebyshev max errors decay geometrically: $0.402$ ($n=5$), $0.109$ ($n=11$), $0.0153$ ($n=21$), $2.89\times 10^{-4}$ ($n=41$).

### Solution 14 — Pre-Coercion Input Validator
Inspect `arr.dtype` for `np.ndarray` inputs and walk nested `Sequence` structures for Python lists/tuples before calling `np.array(..., dtype=np.float64, copy=True)`, ensuring `TypeError` for wrong element types and `ValueError` for ragged or non-finite inputs.
