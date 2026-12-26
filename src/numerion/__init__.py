"""NUMERION — Educational numerical methods and scientific computation library.

Milestone M05 (`0.5.0-dev` / PEP 440 `0.5.0.dev0`) preserves the frozen M01–M03
computational core byte-identically and delivers comprehensive mathematical
verification, fault-sensitivity analysis, reproducible benchmarking, compatibility
verification, hardened Scientific Studio verification, and release engineering:
- Root finding (:mod:`numerion.roots`)
- Composite numerical integration (:mod:`numerion.integration`)
- Dense pivoted linear algebra (:mod:`numerion.linalg`)
- Barycentric polynomial interpolation (:mod:`numerion.interpolation`)
- Explicit fixed-step ODE solvers (:mod:`numerion.ode`)
- Error, residual, backward-error, and convergence analysis (:mod:`numerion.analysis`)
- Structured exceptions (:mod:`numerion.exceptions`)
"""

from __future__ import annotations

from numerion.analysis import (
    absolute_error,
    estimate_convergence_order,
    normalized_backward_error,
    relative_error,
    residual,
)
from numerion.exceptions import (
    NonFiniteEvaluationError,
    NumerionError,
    NumerionNumericalError,
    NumerionValidationError,
    SingularMatrixError,
)
from numerion.integration import (
    QuadratureResult,
    simpson,
    trapezoidal,
)
from numerion.interpolation import BarycentricInterpolator
from numerion.linalg import (
    LinearSolveResult,
    LUFactorization,
    backward_substitute,
    forward_substitute,
    gaussian_solve,
    lu_factor,
    lu_solve,
)
from numerion.ode import (
    ODEResult,
    ODETerminationReason,
    euler,
    rk2,
    rk4,
)
from numerion.roots import (
    BisectionResult,
    RootResult,
    RootTraceEntry,
    TerminationReason,
    bisect,
    newton,
    secant,
)

__version__ = "0.5.0.dev0"

__all__ = [
    "__version__",
    # Exceptions
    "NumerionError",
    "NumerionValidationError",
    "NumerionNumericalError",
    "NonFiniteEvaluationError",
    "SingularMatrixError",
    # Root finding (M01)
    "TerminationReason",
    "RootTraceEntry",
    "RootResult",
    "BisectionResult",
    "bisect",
    "newton",
    "secant",
    # Numerical integration (M01)
    "QuadratureResult",
    "trapezoidal",
    "simpson",
    # Dense linear algebra (M02)
    "LUFactorization",
    "LinearSolveResult",
    "lu_factor",
    "forward_substitute",
    "backward_substitute",
    "lu_solve",
    "gaussian_solve",
    # Polynomial interpolation (M02)
    "BarycentricInterpolator",
    # Explicit fixed-step ODE solvers (M03)
    "ODETerminationReason",
    "ODEResult",
    "euler",
    "rk2",
    "rk4",
    # Numerical analysis (M01 + M02)
    "absolute_error",
    "relative_error",
    "estimate_convergence_order",
    "residual",
    "normalized_backward_error",
]
