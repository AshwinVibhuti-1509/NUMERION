# NUMERION M02 Exercise Hints

1. **Hint 1**: Compute $m = 1/\varepsilon = 10^{16}$, then $u_{22} = 1 - m$, noting that $1 - 10^{16}$ rounds to $-10^{16}$ in IEEE-754 float64.
2. **Hint 2**: Place `0.0` at `(0, 0)` to force a swap at $k=0$, and make row 3 have the largest magnitude in column 1 after step 0.
3. **Hint 3**: `np.argmax(np.abs(U[k:, k]))` deterministically returns the first index achieving the maximum.
4. **Hint 4**: In Python/NumPy, `L[i, :i] @ y[:i]` works identically whether `y` has shape `(n,)` or `(n, k)`.
5. **Hint 5**: Use `time.perf_counter()` over repeated runs and take the minimum to reduce OS scheduling noise.
6. **Hint 6**: Express $\|A\|_\infty = m_A 2^{e_A}$ and $\|\hat{x}\|_\infty = m_x 2^{e_x}$ via `math.frexp`; add exponents instead of multiplying raw floats.
7. **Hint 7**: Build $H_{ij} = \text{Fraction}(1, i+j+1)$ and pick $x_{\text{exact}} = [1, \dots, 1]$ so $b = H x_{\text{exact}}$ is exact in rational arithmetic.
8. **Hint 8**: `W = np.eye(n) - np.tril(np.ones((n, n)), -1); W[:, -1] = 1.0`. Every column $k < n-1$ has max magnitude $1.0$ already on the diagonal.
9. **Hint 9**: Compare `e_sub - e_piv + e_ukm` against `e_uim - 53` using `math.frexp` whenever `sub != 0` and `sub / piv == 0`.
10. **Hint 10**: Without scaling, on $[-10, 10]$ each factor $(x_j - x_k)$ is $O(10)$, so 60 factors produce $10^{60}$ (or $10^{300+}$ for larger spans).
11. **Hint 11**: Count `np.count_nonzero(diffs < 0.0)` for the sign, sum `-np.log(np.abs(diffs))` for `log_inv`, and subtract `0.5 * (max + min)` before `np.exp`.
12. **Hint 12**: `1.0 / 1e-320` overflows float64 (`> 1.797e308`), whereas `1e-320 / 1e-320 == 1.0`.
13. **Hint 13**: Chebyshev nodes of the first kind are $x_k = \cos((2k+1)\pi / (2n))$ for $k = 0, \dots, n-1$.
14. **Hint 14**: Check `isinstance(obj, np.ndarray)` first for `dtype == np.bool_`, `complexfloating`, `object`, and non-numeric kinds; recurse on Python sequences to detect ragged lengths and `bool`/`str`/`complex` leaves.
