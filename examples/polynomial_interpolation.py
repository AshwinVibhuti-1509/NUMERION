"""Example: Barycentric polynomial interpolation on Chebyshev nodes for Runge's function."""

from __future__ import annotations

import numpy as np

from numerion import BarycentricInterpolator


def runge(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + 25.0 * x**2)


def main() -> None:
    n = 25
    k = np.arange(n)
    cheb_nodes = np.cos((2 * k + 1) * np.pi / (2 * n))
    interp = BarycentricInterpolator(cheb_nodes, runge(cheb_nodes))

    qs = np.linspace(interp.domain[0], interp.domain[1], 501)
    max_err = float(np.max(np.abs(interp(qs) - runge(qs))))
    print(f"Chebyshev nodes n={n}, domain={interp.domain}")
    print(f"Max absolute error on 501 grid points: {max_err:.3e}")


if __name__ == "__main__":
    main()
