# NUMERION M01-R1 — Mathematical Derivations

## 1. Sterbenz's Lemma & Logarithmic Ratio Stability
Let $a, b > 0$ be finite IEEE-754 binary64 numbers with $a > b$. If $a - b \le b$ (checked as `hi - lo <= lo` to avoid subnormal rounding in `0.5 * hi`), Sterbenz's Lemma guarantees that $d = a - b$ is exact in IEEE-754 arithmetic, so $\ln(a/b) = \operatorname{log1p}(d/b)$ avoids cancellation for nearby operands. Otherwise $\ln(a) - \ln(b)$ avoids overflow/underflow in $a/b$.

## 2. Bisection Convergence & Candidate-Specific Enclosure
For $f \in C[a_0, b_0]$ with $f(a_0)f(b_0) < 0$, exact-arithmetic midpoint $m_k$ satisfies $|m_k - x^*| \le (b_0 - a_0)/2^k$. During floating-point midpoint stagnation ($m = a$ or $m = b$), returning an endpoint $x \in \{a, b\}$ yields candidate-specific enclosure $\delta(x; a, b) = \max(x - a, b - x) = b - a$, which is larger than the half-width $(b - a)/2$.

## 3. Newton-Raphson Local Quadratic Convergence
For a **simple** root $x^*$ ($f'(x^*) \ne 0$) with sufficient regularity ($f \in C^2$ near $x^*$) and a close enough initial guess:
$$e_{k+1} = \frac{f''(\xi_k)}{2 f'(x_k)} e_k^2 \implies \lim_{k\to\infty} \frac{|e_{k+1}|}{|e_k|^2} = \left|\frac{f''(x^*)}{2 f'(x^*)}\right|.$$
*Note*: Special cases (e.g., affine functions or inflection roots where $f''(x^*) = 0$) can converge faster than order 2, whereas multiple roots ($f'(x^*) = 0$) degrade to linear convergence.

## 4. Secant Method & Superlinear Order
Under nondegenerate local assumptions ($f \in C^2$, $f'(x^*) \ne 0$, $f''(x^*) \ne 0$, and sufficiently close distinct seeds), $e_{k+1} \approx \frac{f''(x^*)}{2 f'(x^*)} e_k e_{k-1}$, giving asymptotic order $p = \frac{1 + \sqrt{5}}{2} \approx 1.618$.

## 5. Composite Trapezoidal Rule
With uniform $h = (b - a)/n$ and signed error convention $E_T = I(f) - T_n(f)$:
$$T_n(f) = \frac{h}{2}\left[f(x_0) + 2\sum_{i=1}^{n-1} f(x_i) + f(x_n)\right], \qquad E_T = -\frac{b - a}{12} h^2 f''(\xi) \quad (f \in C^2[a, b]).$$

## 6. Composite Simpson's 1/3 Rule & Smoothness Caveat
For even $n$:
$$S_n(f) = \frac{h}{3}\left[f(x_0) + 4\sum_{j=0}^{n/2 - 1} f(x_{2j+1}) + 2\sum_{j=1}^{n/2 - 1} f(x_{2j}) + f(x_n)\right], \qquad E_S = -\frac{b - a}{180} h^4 f^{(4)}(\xi) \quad (f \in C^4[a, b]).$$
*Important distinction*: $f \in C^4[a, b]$ is a **sufficient** condition for $O(h^4)$ convergence, not a necessary condition in every isolated case (for instance, piecewise-smooth functions whose singularities align with panel boundaries can still exhibit high-order convergence). Similarly, `math.fsum` improves floating-point accumulation accuracy in $O(1)$ memory but does not universally eliminate all rounding error, callback cancellation, or mathematical overflow.

## 7. Empirical Convergence Order
For $e(h) \approx C h^p$, $p_k = \ln(e_{k-1}/e_k) / \ln(h_{k-1}/h_k)$. A zero or negative empirical order means measured errors stopped decreasing or grew during refinement; it does **not** uniquely establish roundoff contamination (other causes include non-asymptotic pre-regime behavior, grid misalignment, or implementation defects).
