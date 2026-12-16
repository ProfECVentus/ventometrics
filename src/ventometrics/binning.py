"""Binning helpers."""

from __future__ import annotations

import numpy as np

__all__ = ["bin_index", "centred_edges"]


def bin_index(x, edges) -> np.ndarray:
    """Index of the bin each value falls into, ``edges[i] <= x < edges[i + 1]``.

    Values below the first edge, at or above the last edge, or NaN give -1.

    Example:
        >>> bin_index([0.1, 1.5, 9.0, np.nan], [0, 1, 2]).tolist()
        [0, 1, -1, -1]
    """
    edges = np.asarray(edges, dtype=float)
    if np.isnan(edges).any():
        raise ValueError("edges contain NaN")
    if np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be strictly increasing")
    x = np.asarray(x, dtype=float)
    idx = np.searchsorted(edges, x, side="right") - 1
    idx[(idx < 0) | (idx >= edges.size - 1) | np.isnan(x)] = -1
    return idx


def centred_edges(first_centre: float, last_centre: float, width: float) -> np.ndarray:
    """Bin edges for bins of ``width`` centred on ``first_centre`` ... ``last_centre``."""
    n = int(round((last_centre - first_centre) / width)) + 1
    centres = first_centre + np.arange(n) * width
    return np.append(centres - width / 2.0, centres[-1] + width / 2.0)
