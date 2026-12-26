# NUMERION M01 — 7-Lesson Numerical Methods Study Guide

**Owner**: Ashwin Vibhuti (Computer Science & Data Science, RV College of Engineering)  
**Milestone**: `NUMERION-M01` (`0.1.0-dev` / `0.1.0.dev0`)

This study guide organizes the scalar computational core of NUMERION into seven progressive lessons connecting mathematical theory, IEEE-754 binary64 floating-point behavior, and explicit Python implementation.

## Lesson 1: IEEE-754 Binary64 Arithmetic, Rounding & Sterbenz's Lemma
- **Objectives**: Understand machine epsilon ($\varepsilon \approx 2.22 \times 10^{-16}$), ULP spacing, subnormal numbers ($\approx 5 \times 10^{-324}$), catastrophic cancellation, and Sterbenz's Lemma.
- **Code connection**: `src/numerion/_validation.py`, `src/numerion/analysis.py` (`_log_ratio`).
- **Reading**: `derivations/DERIVATIONS.md` §1; `worked_examples/WORKED_EXAMPLES.md` Example 1.

## Lesson 2: Bisection Method & Candidate-Specific Enclosure
- **Objectives**: Prove global convergence under the Intermediate Value Theorem; distinguish exact-arithmetic half-width $(b - a)/2$ from candidate-specific enclosure $\max(x - a, b - x)$ during floating-point midpoint stagnation.
- **Code connection**: `src/numerion/roots.py` (`bisect`, `BisectionResult`).
- **Reading**: `derivations/DERIVATIONS.md` §2; `worked_examples/WORKED_EXAMPLES.md` Example 2.

## Lesson 3: Newton-Raphson & Local Quadratic Convergence
- **Objectives**: Derive the Newton step from first-order Taylor expansion; analyze quadratic convergence $e_{k+1} \approx \frac{f''(x^*)}{2f'(x^*)} e_k^2$; identify zero-derivative, divergence, and unchanged-iterate stagnation failure modes.
- **Code connection**: `src/numerion/roots.py` (`newton`).
- **Reading**: `derivations/DERIVATIONS.md` §3; `worked_examples/WORKED_EXAMPLES.md` Example 3.

## Lesson 4: Secant Method, Superlinear Order & Exponent Balancing
- **Objectives**: Replace $f'(x_k)$ with a finite-difference slope; understand golden-ratio superlinear convergence ($p = \phi \approx 1.618$); prevent denominator cancellation and avoidable intermediate overflow/underflow via `math.frexp`/`math.ldexp`.
- **Code connection**: `src/numerion/roots.py` (`secant`, `_secant_balanced_step`).
- **Reading**: `derivations/DERIVATIONS.md` §4; `worked_examples/WORKED_EXAMPLES.md` Example 4.

## Lesson 5: Composite Trapezoidal Rule & $O(h^2)$ Error Analysis
- **Objectives**: Derive the composite trapezoidal rule and Euler-Maclaurin / Peano error term $E_T = -\frac{b-a}{12}h^2 f''(\xi)$ (under signed error convention `exact - estimate`); verify exactness on linear polynomials.
- **Code connection**: `src/numerion/integration.py` (`trapezoidal`).
- **Reading**: `derivations/DERIVATIONS.md` §5; `worked_examples/WORKED_EXAMPLES.md` Example 5.

## Lesson 6: Composite Simpson's 1/3 Rule, $O(h^4)$ Accuracy & Streaming Summation
- **Objectives**: Derive Simpson's 1/3 rule from quadratic Lagrange interpolation; explain why cubic polynomials are integrated exactly ($E_S = -\frac{b-a}{180}h^4 f^{(4)}(\xi)$); understand streaming `math.fsum` $O(1)$ memory accumulation and grid-collapse detection.
- **Code connection**: `src/numerion/integration.py` (`simpson`, `_stream_weighted_terms`).
- **Reading**: `derivations/DERIVATIONS.md` §6; `worked_examples/WORKED_EXAMPLES.md` Example 6.

## Lesson 7: Empirical Convergence Order & Scientific Verification
- **Objectives**: Estimate convergence order $p_k = \ln(e_{k-1}/e_k) / \ln(h_{k-1}/h_k)$ without cancellation or overflow; interpret zero and negative empirical orders honestly; apply differential (`mpmath`, `scipy`, `Fraction`) and regression testing.
- **Code connection**: `src/numerion/analysis.py` (`estimate_convergence_order`), `tests/differential/test_differential.py`.
- **Reading**: `derivations/DERIVATIONS.md` §7; `exercises/EXERCISES.md`; `interview_questions/INTERVIEW_QUESTIONS.md`.
