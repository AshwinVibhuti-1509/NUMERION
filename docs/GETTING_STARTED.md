# Getting Started with NUMERION

Navigation: [README](../README.md) | [Installation](INSTALLATION.md) | [API Reference](API_REFERENCE.md) | [Scientific Studio](SCIENTIFIC_STUDIO.md) | [Case Studies](CASE_STUDIES.md)

## 1. Verify Your Installation

After installing NUMERION (see [INSTALLATION.md](INSTALLATION.md)), confirm the installed version and import path:

```python
import numerion

assert numerion.__version__ == "0.5.0.dev0"
print("Loaded NUMERION", numerion.__version__)
```

## 2. First Computation: Checking Diagnostics Before Consuming Results

Every NUMERION solver returns explicit diagnostics. Always inspect `converged`, `success`, or backward-error fields before relying on a numerical value:

```python
import math
from numerion import ODETerminationReason, bisect, rk4

root = bisect(lambda x: x * x - 2.0, 1.0, 2.0, atol=1e-12, rtol=1e-12)
assert root.converged and root.root is not None
assert abs(root.root - math.sqrt(2.0)) <= float(root.candidate_enclosure) + 1e-15

ode = rk4(lambda _t, y: -2.0 * y, (0.0, 1.0), 1.0, 80)
assert ode.success and ode.termination_reason == ODETerminationReason.COMPLETED
assert abs(float(ode.y[-1]) - math.exp(-2.0)) < 1e-8
```

## 3. Essential Developer Commands

| Task | Command |
| :--- | :--- |
| Run unit & regression tests | `python -m pytest` |
| Run Ruff lint & format check | `ruff check src tests examples experiments benchmarks tools` |
| Run all 3 applied case studies | `python examples/case_study_rc_circuit.py` (and `sensor_calibration`, `thermal_network`) |
| Regenerate 15 scientific figures | `python tools/generate_scientific_figures.py` |
| Execute all 10 notebooks cleanly | `python tools/verify_notebooks.py` |
| Audit API signatures & doc links | `python tools/audit_api_documentation.py` |
| Build wheel and source dist | `python -m build` |

## 4. Next Steps

- Work through the ten interactive laboratories in [SCIENTIFIC_STUDIO.md](SCIENTIFIC_STUDIO.md).
- Explore integrated multi-method workflows in [CASE_STUDIES.md](CASE_STUDIES.md).
- Consult [TROUBLESHOOTING.md](TROUBLESHOOTING.md) if you encounter environment or numerical errors.
