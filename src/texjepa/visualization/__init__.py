"""Visualization helpers and shared publication palette.

The canonical figure-generation entry point is the repository script
``scripts/plot_figures.py`` (kept as a script so figures can be regenerated
without importing the full package). This module exposes the colour palette
and style constants for reuse in notebooks and future plotting code.
"""

from __future__ import annotations

PALETTE: dict[str, str] = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "gray": "#6E6E6E",
    "dark": "#1F2D3A",
}

DPI_CORE = 300
DPI_ARCHITECTURE = 600

__all__ = ["PALETTE", "DPI_CORE", "DPI_ARCHITECTURE"]
