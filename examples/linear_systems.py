"""Example: Solving dense linear systems with partial pivoting and diagnostics."""

from __future__ import annotations

import numpy as np

from numerion import gaussian_solve


def main() -> None:
    A = np.array(
        [
            [0.0, 2.0, 1.0],
            [1.0, -2.0, -3.0],
            [-1.0, 1.0, 2.0],
        ],
        dtype=np.float64,
    )
    b = np.array([-8.0, 0.0, 3.0], dtype=np.float64)

    result = gaussian_solve(A, b)
    print("Solution x:               ", result.solution)
    print("Row swaps performed:      ", result.swap_count)
    print("Residual inf-norm:        ", f"{result.residual_inf_norm:.3e}")
    print("Normalized backward error:", f"{result.normalized_backward_error:.3e}")


if __name__ == "__main__":
    main()
