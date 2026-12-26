# Troubleshooting NUMERION & Scientific Studio

Navigation: [README](../README.md) | [Installation](INSTALLATION.md) | [Getting Started](GETTING_STARTED.md) | [API Reference](API_REFERENCE.md)

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| `ERROR: Package 'numerion' requires a different Python` | Interpreter is Python `< 3.12` | Create a virtual environment with Python 3.12 or 3.13 (`py -3.12 -m venv .venv` or `python3.12 -m venv .venv`). |
| `ModuleNotFoundError: No module named 'numerion'` in Jupyter | Notebook is using a different Python kernel | Launch JupyterLab from the installed venv (`.venv\Scripts\python.exe -m jupyterlab`) and select that venv's Python 3 kernel. |
| `ModuleNotFoundError: No module named 'numpy'` | Core dependency not installed in active venv | Install the wheel or editable package with `python -m pip install -e .` (or install `numpy>=2.1,<3.0`). |
| `ModuleNotFoundError: No module named 'nbclient'` or `'matplotlib'` | Runtime-only install used for notebook/figure workflow | Install the `edu` extra: `python -m pip install -e ".[dev,edu]"`. |
| `numerion.__file__` points inside `src/` during wheel testing | Source-tree import shadowing from repository root | Run wheel/sdist verification from outside the repository directory (e.g., a temporary folder). |
| `NumerionValidationError` on interpolation query | Query point lies outside `[min(nodes), max(nodes)]` | Keep queries inside `interp.domain`, or opt in explicitly with `allow_extrapolation=True` while recognizing polynomial divergence risks. |
| `NumerionNumericalError` on extreme-scale ODE/quadrature/LU | Subnormal underflow, distorted grid, or unresolved severe cancellation | Rescale physical units to well-scaled `float64` magnitudes; NUMERION intentionally fails closed rather than returning misleading zeros. |
| `RootResult.converged is False` | `max_iter` reached, zero derivative, denominator cancellation, or stagnation | Inspect `result.termination_reason`, improve initial guess/bracket, or increase `max_iter`. |
| `ODEResult.success is False` | Non-finite derivative or state (e.g., blow-up or unstable step size) | Inspect `result.termination_reason` (`non_finite_derivative` / `non_finite_state`); `result.t` and `result.y` contain only the valid finite prefix. |
