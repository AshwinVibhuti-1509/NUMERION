# NUMERION M03 Exercise Hints

1. Subtract $y_n + h f(t_n, y_n)$ from the Taylor series of $y(t_n + h)$ and count how many steps $N = (t_1 - t_0)/h$ accumulate.
2. Use the two-variable Taylor expansion $f(t + \delta t, y + \delta y) = f + \delta t\, f_t + \delta y\, f_y + \mathcal{O}(h^2)$ and recall $y'' = f_t + f f_y$.
3. For Midpoint, evaluate $f$ at $y_{\text{mid}} = 1 + 0.1(1) = 1.1$; for Heun, evaluate $f$ at $y_{\text{pred}} = 1 + 0.2(1) = 1.2$.
4. Substitute $f(t, y) = g(t)$ into $k_1, k_2, k_3, k_4$; note that $k_2$ and $k_3$ become identical.
5. Count stages per step ($1, 2, 4$). Compare $h$ for Euler ($1/100$) vs. $h^4$ for RK4 ($(1/25)^4$).
6. Set $y_0 = \theta$ and $y_1 = \theta'$, then write $y_0'$ and $y_1'$ in terms of $t, y_0, y_1$.
7. Write $z = x + i y$ and square both sides of $|(1 + x) + i y| \le 1$.
8. Try $y' = -y$, $h = 1$ ($z = -1$). What is $R_1(-1)$ versus $e^{-1}$?
9. Factor out $z$ from $R_4(z) - 1 = z(1 + z/2 + z^2/6 + z^3/24)$ and bracket the root of the cubic on $[-3, -2]$.
10. Expand $u_{n+1}^2 + v_{n+1}^2 = (u_n + h v_n)^2 + (v_n - h u_n)^2$ and observe the cross terms cancel!
11. Stability requires $|1 + h \lambda_2| \le 1$, i.e., $h \le 2 / |\lambda_2|$.
12. Check the sign of $z = h \lambda$ when $h < 0$ and $\lambda < 0$: the product is positive!
13. Recall D-05: validation runs **before** the zero-length short-circuit, and `f` is never called.
14. Remember M03's shape preservation rule: scalars/0-D arrays produce 1D `(m,)`, while any 1D sequence/array produces 2D `(m, d)`.
15. In RK4, $k_1, k_2, k_3, k_4$ must all coexist for the final weighted sum. What happens if `k2` overwrites the memory of `k1`?
16. At $t = 10^{16} \in [2^{53}, 2^{54})$, ULP is $2^{53 - 52} = 2.0$. Compare `dt` against $h_{\text{nom}} = 0.25$.
17. Think about memory retention: if `t_grid` had 1001 elements and you return a view `t_grid[:4]`, Python cannot garbage-collect the 1001-element buffer!
18. Trace `math.frexp(k)` when `k = 1e308` (`2*k` overflows float64) and `dt = 1e-307`: their exponents combine in integer exponent space before `math.ldexp` reconstructs `10.0` per step (`100.0` over 10 steps).
