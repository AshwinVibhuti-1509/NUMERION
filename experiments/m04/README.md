# NUMERION Scientific Studio (`experiments/m04/`)

This directory contains the M04 Scientific Studio assets:

- `notebooks/`: Ten clean, independently executable Jupyter notebooks (`00_welcome.ipynb` through `09_thermal_network.ipynb`).
- `figures/`: Fifteen reproducibly generated scientific figures (PNG + selected SVG vector editions) and `figure_manifest.json`.
- `studio_style.py`: Shared Matplotlib styling helper kept outside `src/numerion/`.

## Reproducible Commands

```powershell
# Regenerate all 15 scientific figures
python tools/generate_scientific_figures.py

# Execute all 10 notebooks in fresh kernels (fail-closed)
python tools/verify_notebooks.py --output-dir experiments/m04/results/manual_run
```

See [../../docs/SCIENTIFIC_STUDIO.md](../../docs/SCIENTIFIC_STUDIO.md) and [../../docs/CASE_STUDIES.md](../../docs/CASE_STUDIES.md).
