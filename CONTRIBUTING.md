# Contributing to NUMERION

NUMERION follows a milestone-gated engineering workflow under PROJECT FORGE:

1. **Preserve Core Isolation (D-01)**: `src/numerion/` in M01 must remain 100% Python standard library. Do not add third-party runtime imports without an approved milestone transition (NumPy enters in M02).
2. **Honor Mathematical Contracts**: All changes to root finding, quadrature, or convergence analysis must preserve the invariants in `docs/NUMERICAL_CONTRACTS.md` and pass `tests/regression/test_regression_m01.py`.
3. **Code Style & Typing**: Target Python 3.12+, keep type annotations complete, and format/lint with `ruff check .` (configured in `pyproject.toml`).
4. **Testing**: Run `pytest` (with `.[dev,verify]` installed) or `python -m unittest discover -s tests -t . -v` before proposing changes.
