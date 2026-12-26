# Applied Computational Case Studies

Navigation: [README](../README.md) | [Scientific Studio](SCIENTIFIC_STUDIO.md) | [API Reference](API_REFERENCE.md) | [Limitations](LIMITATIONS.md)

All three case studies use **explicitly illustrative parameters or synthetic analytical data**. They are educational mathematical simulations, not experimentally validated physical datasets or certified engineering design tools.

## 1. Case Study 01 — Idealized RC Capacitor Discharge
- **Script**: [examples/case_study_rc_circuit.py](../examples/case_study_rc_circuit.py)
- **Notebook**: [experiments/m04/notebooks/07_rc_circuit.ipynb](../experiments/m04/notebooks/07_rc_circuit.ipynb)
- **Figure**: [fig13_case_study_rc.png](../experiments/m04/figures/fig13_case_study_rc.png)
- **Model**: $dV/dt = -V/(RC)$ with $R = 1000\,\Omega$, $C = 0.001\,\mathrm{F}$ ($\tau = 1.0\,\mathrm{s}$), $V(0) = 5.0\,\mathrm{V}$, $T = 5.0\,\mathrm{s}$.
- **Verification**: Observed endpoint-error refinement orders on the tested grids are close to the theoretical 1, 2, and 4 (an empirical refinement measurement on this one problem, not proof of asymptotic convergence); threshold crossing $V(t^*) = 1.0\,\mathrm{V}$ via `bisect` on both the analytical curve (error $< 10^{-12}\,\mathrm{s}$) and a locally interpolated RK4 trajectory (error $< 10^{-6}\,\mathrm{s}$, explicitly distinguished from built-in event detection); and dissipated energy $\int_0^T V(t)^2/R\,dt$ via `trapezoidal`/`simpson` matching $E(0) - E(T)$.

## 2. Case Study 02 — Synthetic Thermal Sensor Calibration & Inversion
- **Script**: [examples/case_study_sensor_calibration.py](../examples/case_study_sensor_calibration.py)
- **Notebook**: [experiments/m04/notebooks/08_sensor_calibration.ipynb](../experiments/m04/notebooks/08_sensor_calibration.ipynb)
- **Figure**: [fig14_case_study_sensor.png](../experiments/m04/figures/fig14_case_study_sensor.png)
- **Model**: Synthetic curve $V(T) = 0.5 + 0.01\,T + 2\times 10^{-5}\,T^2$ on $0 \le T \le 100\,^\circ\mathrm{C}$ (strictly monotonic).
- **Verification**: Confirms held-out clean interpolation error $< 10^{-13}\,\mathrm{V}$, inverse root $T(1.15\,\mathrm{V})$ error $< 10^{-11}\,^\circ\mathrm{C}$, perturbation sensitivity matching first-order $dT/dV$, deterministic seeded synthetic noise (`seed=42`, $\sigma = 5\,\mathrm{mV}$) demonstrating why high-degree interpolation is **not** denoising, and default extrapolation rejection (`NumerionValidationError`).

## 3. Case Study 03 — Lumped 4-Node Thermal Network Analysis
- **Script**: [examples/case_study_thermal_network.py](../examples/case_study_thermal_network.py)
- **Notebook**: [experiments/m04/notebooks/09_thermal_network.ipynb](../experiments/m04/notebooks/09_thermal_network.ipynb)
- **Figure**: [fig15_case_study_thermal.png](../experiments/m04/figures/fig15_case_study_thermal.png)
- **Model**: Steady-state $GT = q + g_{\text{amb}} T_{\text{amb}}$ and transient $C\,dT/dt = q + g_{\text{amb}} T_{\text{amb}} - GT$ across 4 lumped nodes (Die, Heat Spreader, Heatsink Base, Fin Array) at $T_{\text{amb}} = 25\,^\circ\mathrm{C}$.
- **Verification**: Confirms reusable `lu_factor` + `lu_solve` across idle/nominal/peak loads with normalized backward error $< 10^{-14}$, global energy balance $\sum g_{\text{amb}}(T - T_{\text{amb}}) = \sum q$, $-25\%$ airflow sensitivity, and `rk4` transient warm-up ($t = 120\,\mathrm{s}$, $h = 0.05\,\mathrm{s}$) matching steady state within $10^{-4}\,^\circ\mathrm{C}$.
