"""Example: Reusing a single LU factorization across multiple right-hand sides."""

from __future__ import annotations

import numpy as np

from numerion import lu_factor, lu_solve


def main() -> None:
    A = np.array(
        [
            [4.0, -1.0, 0.0, 0.0],
            [-1.0, 4.0, -1.0, 0.0],
            [0.0, -1.0, 4.0, -1.0],
            [0.0, 0.0, -1.0, 3.0],
        ],
        dtype=np.float64,
    )
    fac = lu_factor(A)
    print(f"Factorized A: swaps={fac.swap_count}, min|pivot|={fac.min_abs_pivot:.4g}")

    # Solve for three right-hand sides simultaneously as a 2D (n, k) matrix
    B = np.array(
        [
            [15.0, 1.0, 0.0],
            [10.0, 0.0, 1.0],
            [10.0, 0.0, 0.0],
            [10.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    res = lu_solve(fac, B, A=A)
    print("Solutions (columns):\n", res.solution)
    print("Per-column normalized backward errors:", res.normalized_backward_error)


if __name__ == "__main__":
    main()
