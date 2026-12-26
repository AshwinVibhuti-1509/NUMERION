# NUMERION M01-R1 — Reference Solutions (Attempt Exercises First!)

These minimal standalone reference snippets do not import `numerion`.

## Solution 1: Minimal Bisection
```python
import math

def my_bisect(f, a, b, *, atol=1e-12, rtol=1e-12, max_iter=100):
    if a > b:
        a, b = b, a
    fa, fb = float(f(a)), float(f(b))
    evals = 2
    if fa == 0.0:
        return {"root": a, "residual": 0.0, "iterations": 0, "evals": 1, "converged": True, "enclosure": 0.0}
    if fb == 0.0:
        return {"root": b, "residual": 0.0, "iterations": 0, "evals": 2, "converged": True, "enclosure": 0.0}
    for k in range(1, max_iter + 1):
        r = 0.5 * (b - a)
        m = a + r
        if m == a or m == b:
            x, fx = (a, fa) if abs(fa) <= abs(fb) else (b, fb)
            enc = max(x - a, b - x)
            return {"root": x, "residual": fx, "iterations": k - 1, "evals": evals, "converged": enc <= atol + rtol * abs(x), "enclosure": enc}
        fm = float(f(m))
        evals += 1
        enc = max(m - a, b - m)
        if fm == 0.0 or enc <= atol + rtol * abs(m):
            return {"root": m, "residual": fm, "iterations": k, "evals": evals, "converged": True, "enclosure": 0.0 if fm == 0.0 else enc}
        if (fa > 0.0) == (fm > 0.0):
            a, fa = m, fm
        else:
            b, fb = m, fm
    return {"root": m, "residual": fm, "iterations": max_iter, "evals": evals, "converged": False, "enclosure": enc}
```

## Solution 2 & 3: Minimal Newton & Exponent-Balanced Secant
```python
import math, sys

def my_newton(f, df, x0, *, atol=1e-12, rtol=1e-12, max_iter=50):
    x = float(x0)
    fx = float(f(x))
    for k in range(1, max_iter + 1):
        dfx = float(df(x))
        if dfx == 0.0:
            return {"root": x, "residual": fx, "iterations": k - 1, "converged": False}
        x_next = x - fx / dfx
        if x_next == x:
            return {"root": x, "residual": fx, "iterations": k - 1, "converged": False}
        fx_next = float(f(x_next))
        if fx_next == 0.0 or abs(x_next - x) <= atol + rtol * abs(x_next):
            return {"root": x_next, "residual": fx_next, "iterations": k, "converged": True}
        x, fx = x_next, fx_next
    return {"root": x, "residual": fx, "iterations": max_iter, "converged": False}

def my_secant(f, x0, x1, *, atol=1e-12, rtol=1e-12, max_iter=50):
    x0, x1 = float(x0), float(x1)
    f0, f1 = float(f(x0)), float(f(x1))
    for k in range(1, max_iter + 1):
        denom, dx = f1 - f0, x1 - x0
        if denom == 0.0 or abs(denom) <= 10.0 * sys.float_info.epsilon * max(abs(f1), abs(f0)):
            return {"root": x1, "residual": f1, "iterations": k - 1, "converged": False}
        mf, ef = math.frexp(f1); mdx, edx = math.frexp(dx); md, ed = math.frexp(denom)
        x_next = x1 - math.ldexp((mf * mdx) / md, ef + edx - ed)
        if x_next == x1:
            return {"root": x1, "residual": f1, "iterations": k - 1, "converged": False}
        f_next = float(f(x_next))
        if f_next == 0.0 or abs(x_next - x1) <= atol + rtol * abs(x_next):
            return {"root": x_next, "residual": f_next, "iterations": k, "converged": True}
        x0, f0, x1, f1 = x1, f1, x_next, f_next
    return {"root": x1, "residual": f1, "iterations": max_iter, "converged": False}
```

## Solution 4 & 5: Streaming Trapezoidal & Simpson with Exponent Balancing
```python
import math

def _mul_div(a, b, d):
    if a == 0.0 or b == 0.0:
        return 0.0
    ma, ea = math.frexp(a); mb, eb = math.frexp(b); md, ed = math.frexp(d)
    return math.ldexp((ma * mb) / md, ea + eb - ed)

def my_trapezoidal(f, a, b, n):
    h = (b - a) / n
    def gen():
        for i in range(n + 1):
            x = a if i == 0 else (b if i == n else a + i * h)
            fx = float(f(x))
            yield fx
            if 0 < i < n:
                yield fx
    return _mul_div(h, math.fsum(gen()), 2.0)

def my_simpson(f, a, b, n):
    if n % 2 != 0:
        raise ValueError("n must be even")
    h = (b - a) / n
    def gen():
        for i in range(n + 1):
            x = a if i == 0 else (b if i == n else a + i * h)
            fx = float(f(x))
            reps = 1 if (i == 0 or i == n) else (4 if i % 2 == 1 else 2)
            for _ in range(reps):
                yield fx
    return _mul_div(h, math.fsum(gen()), 3.0)
```

## Solution 6 & 7: Errors & Sterbenz Convergence Order
```python
import math

def my_abs_error(approx, ref):
    return abs(approx - ref)

def my_rel_error(approx, ref):
    if ref == 0.0:
        if approx == 0.0:
            return 0.0
        raise ZeroDivisionError("reference is 0.0")
    return abs(approx - ref) / abs(ref)

def _log_ratio(a, b):
    if a == b:
        return 0.0
    sign, (hi, lo) = (1.0, (a, b)) if a > b else (-1.0, (b, a))
    diff = hi - lo
    return sign * math.log1p(diff / lo) if diff <= lo else sign * (math.log(hi) - math.log(lo))

def my_convergence_order(hs, es):
    out = []
    for k in range(1, len(hs)):
        if es[k - 1] == 0.0 or es[k] == 0.0:
            out.append(None)
        else:
            p = _log_ratio(es[k - 1], es[k]) / _log_ratio(hs[k - 1], hs[k])
            out.append(p if math.isfinite(p) else None)
    return tuple(out)
```
