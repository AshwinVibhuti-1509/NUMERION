# Installing NUMERION (`0.4.0.dev0`)

Navigation: [README](../README.md) | [Getting Started](GETTING_STARTED.md) | [Scientific Studio](SCIENTIFIC_STUDIO.md) | [Troubleshooting](TROUBLESHOOTING.md)

NUMERION `0.4.0.dev0` is distributed locally as a source archive and wheel (not published on PyPI). It requires **Python `>=3.12`** (targeted on Python 3.12 and 3.13) and **`numpy>=2.1,<3.0`**.

## 1. Runtime-Only Wheel Installation

Use this mode when you only need the 19 numerical APIs with zero optional dependencies:

### Windows 11 (PowerShell)
```powershell
python -m venv .venv_runtime
.venv_runtime\Scripts\python.exe -m pip install path\to\numerion-0.4.0.dev0-py3-none-any.whl
```

### Linux / macOS
```bash
python3 -m venv .venv_runtime
.venv_runtime/bin/python -m pip install path/to/numerion-0.4.0.dev0-py3-none-any.whl
```

> **Offline note**: Installing dependencies (`numpy`, `matplotlib`, `jupyterlab`, etc.) requires network access or a local wheelhouse. Once installed, NUMERION, its examples, figure generator, and all ten Scientific Studio notebooks require no external data downloads and run locally (Jupyter uses localhost loopback IPC for kernels). External-network-denial testing is reported explicitly in the verification matrix.

## 2. Editable Development & Scientific Studio Installation

From the extracted `NUMERION/` repository root:

### Windows 11 (Python 3.12 or 3.13, non-admin)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,edu]"
```
*(Replace `py -3.12` with `python` if using Python 3.13 directly.)*

To include the full mathematical verification stack (`hypothesis`, `mpmath`, `scipy`):
```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev,verify,edu]"
```

### Linux
```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,edu]"
# Or full verification stack:
.venv/bin/python -m pip install -e ".[dev,verify,edu]"
```

## 3. Optional Dependency Groups

| Extra | Packages | Purpose |
| :--- | :--- | :--- |
| *(core)* | `numpy>=2.1,<3.0` | Mandatory runtime dependency only |
| `dev` | `pytest>=8.0`, `ruff>=0.6`, `build>=1.2` | Unit testing, lint/format, wheel/sdist builds |
| `verify` | `pytest>=8.0`, `hypothesis>=6.100`, `mpmath>=1.3`, `scipy>=1.14` | Property-based and high-precision reference verification |
| `edu` | `matplotlib>=3.9`, `mpmath>=1.3`, `jupyterlab>=4.2`, `ipykernel>=6.29`, `nbformat>=5.10`, `nbclient>=0.10` | Scientific Studio notebooks, inline figure rendering (`matplotlib-inline` via `ipykernel`), high-precision reference checks, and reproducible figure gallery |

## 4. Launching NUMERION Scientific Studio

Always launch JupyterLab from the exact virtual environment where `numerion` is installed:

```powershell
.venv\Scripts\python.exe -m jupyterlab experiments\m04\notebooks
```

Inside JupyterLab, select the **Python 3** kernel belonging to `.venv` and verify `numerion.__version__ == "0.4.0.dev0"` in `00_welcome.ipynb`.
