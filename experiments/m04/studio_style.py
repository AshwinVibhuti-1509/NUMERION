"""Shared Matplotlib visualization style for NUMERION Scientific Studio.

Applies a restrained, publication-oriented scientific palette with warm neutral
surfaces, dark ink, copper/amber primary accent, muted secondary colors, and
differentiated line styles and markers so methods remain distinguishable without
relying on color alone. Kept strictly outside ``src/numerion`` so the production
computational package never incurs Matplotlib side effects.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

PALETTE: dict[str, str] = {
    "canvas": "#FAF8F4",
    "axes_bg": "#FFFFFF",
    "ink": "#1F2421",
    "muted_ink": "#4E5550",
    "grid": "#DDD7CC",
    "spine": "#8C857B",
    "copper": "#B85D19",
    "slate": "#2E5A88",
    "sage": "#3A6B5C",
    "plum": "#7A4988",
    "ochre": "#C48A1E",
    "crimson": "#A63A3A",
}

METHOD_STYLES: dict[str, dict[str, object]] = {
    "euler": {"color": PALETTE["slate"], "linestyle": "--", "marker": "o", "linewidth": 1.8},
    "rk2": {"color": PALETTE["sage"], "linestyle": "-.", "marker": "s", "linewidth": 1.9},
    "rk4": {"color": PALETTE["copper"], "linestyle": "-", "marker": "^", "linewidth": 2.1},
    "bisect": {"color": PALETTE["slate"], "linestyle": "--", "marker": "o", "linewidth": 1.8},
    "newton": {"color": PALETTE["copper"], "linestyle": "-", "marker": "^", "linewidth": 2.1},
    "secant": {"color": PALETTE["sage"], "linestyle": "-.", "marker": "s", "linewidth": 1.9},
    "trapezoidal": {"color": PALETTE["slate"], "linestyle": "--", "marker": "o", "linewidth": 1.9},
    "simpson": {"color": PALETTE["copper"], "linestyle": "-", "marker": "^", "linewidth": 2.1},
    "equidistant": {
        "color": PALETTE["crimson"],
        "linestyle": "--",
        "marker": "o",
        "linewidth": 1.8,
    },
    "chebyshev": {"color": PALETTE["copper"], "linestyle": "-", "marker": "^", "linewidth": 2.1},
    "reference": {"color": PALETTE["ink"], "linestyle": ":", "marker": None, "linewidth": 1.6},
}


def get_studio_rcparams() -> dict[str, object]:
    """Return a clean rcParams dictionary for Matplotlib context managers."""
    return {
        "figure.facecolor": PALETTE["canvas"],
        "axes.facecolor": PALETTE["axes_bg"],
        "axes.edgecolor": PALETTE["spine"],
        "axes.linewidth": 0.9,
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["ink"],
        "axes.titlesize": 11.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10.0,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.85,
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.frameon": True,
        "legend.facecolor": PALETTE["canvas"],
        "legend.edgecolor": PALETTE["grid"],
        "legend.fontsize": 8.8,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": PALETTE["canvas"],
        "savefig.dpi": 150,
    }


def positive_finite_mask(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return boolean mask of strictly positive finite values for log-scale plots.

    Exact zeros and non-finite values are masked rather than replaced with
    arbitrary positive floors, keeping logarithmic error plots honest.
    """
    arr = np.asarray(values, dtype=np.float64)
    return np.isfinite(arr) & (arr > 0.0)
