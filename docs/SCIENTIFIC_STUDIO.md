# NUMERION Scientific Studio Guide

Navigation: [README](../README.md) | [Getting Started](GETTING_STARTED.md) | [Case Studies](CASE_STUDIES.md) | [API Reference](API_REFERENCE.md)

**NUMERION Scientific Studio** is the editorial name for NUMERION's collection of ten reproducible Jupyter notebooks (`experiments/m04/notebooks/`), three standalone applied case-study scripts (`examples/case_study_*.py`), and fifteen reproducible scientific figures (`experiments/m04/figures/`). It is not a separate Python library, web application, or dashboard server.

## 1. Notebook Inventory

| ID | File | Core APIs | Mathematical Focus |
| :--- | :--- | :--- | :--- |
| `nb00_welcome` | [00_welcome.ipynb](../experiments/m04/notebooks/00_welcome.ipynb) | All 5 families | Top-level API, result objects, failure semantics |
| `nb01_root_finding` | [01_root_finding.ipynb](../experiments/m04/notebooks/01_root_finding.ipynb) | `bisect`, `newton`, `secant` | `RootTraceEntry`, evaluation counts, stagnation |
| `nb02_numerical_integration` | [02_numerical_integration.ipynb](../experiments/m04/notebooks/02_numerical_integration.ipynb) | `trapezoidal`, `simpson` | Smooth vs. nonsmooth convergence, signed bounds |
| `nb03_linear_algebra` | [03_linear_algebra.ipynb](../experiments/m04/notebooks/03_linear_algebra.ipynb) | `lu_factor`, `lu_solve`, `gaussian_solve` | `PA = LU`, LU reuse, Hilbert conditioning |
| `nb04_interpolation` | [04_interpolation.ipynb](../experiments/m04/notebooks/04_interpolation.ipynb) | `BarycentricInterpolator` | Runge phenomenon, Chebyshev nodes, Higham stability |
| `nb05_differential_equations` | [05_differential_equations.ipynb](../experiments/m04/notebooks/05_differential_equations.ipynb) | `euler`, `rk2`, `rk4` | Scalar/vector IVPs, phase portrait, blow-up prefix |
| `nb06_numerical_stability` | [06_numerical_stability.ipynb](../experiments/m04/notebooks/06_numerical_stability.ipynb) | `euler`, `rk2`, `rk4` | Stability regions, equal eval budget, energy drift |
| `nb07_rc_circuit` | [07_rc_circuit.ipynb](../experiments/m04/notebooks/07_rc_circuit.ipynb) | ODE + `bisect` + quadrature | RC discharge, threshold root, energy balance |
| `nb08_sensor_calibration` | [08_sensor_calibration.ipynb](../experiments/m04/notebooks/08_sensor_calibration.ipynb) | `BarycentricInterpolator` + `bisect` | Synthetic calibration, inversion, noise amplification |
| `nb09_thermal_network` | [09_thermal_network.ipynb](../experiments/m04/notebooks/09_thermal_network.ipynb) | `lu_factor`/`lu_solve` + `rk4` | Steady-state LU reuse + transient thermal warm-up |

## 2. Recommended 6-Step Study Pathway (Pairing with the 41 Independent Exercises)

NUMERION preserves all 41 independent implementation exercises across `learning/exercises/`, `learning/derivations/`, `learning/worked_examples/`, `learning/interview_questions/`, `learning/m02/`, and `learning/m03/`. To maximize conceptual mastery:

1. Study the relevant mathematical lesson in `learning/`.
2. Attempt the independent implementation exercise from scratch (without importing `numerion`).
3. Execute the corresponding Scientific Studio notebook in a fresh kernel.
4. Compare your independent implementation's accuracy and evaluation count against NUMERION.
5. Inspect the frozen production implementation in `src/numerion/`.
6. Review numerical failure modes and regression tests in `tests/`.

## 3. Reproducibility & Output Policy

- Source notebooks under `experiments/m04/notebooks/` are stored clean (without stale outputs).
- Automated fresh-kernel execution via `python tools/verify_notebooks.py` writes executed notebooks and `notebook_execution_report.json` to a separate run directory with `allow_errors=False` and records source SHA-256 fingerprints.
- Every notebook runs offline without `!pip`, `%pip`, network downloads, or hidden cross-notebook state.
