"""Synthetic wind data for tests, examples and teaching."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["weibull_series", "direction_series"]


def weibull_series(index, A: float, k: float, seed: int | None = None, name: str = "ws") -> pd.Series:
    """Independent Weibull distributed wind speeds on ``index`` (scale ``A``, shape ``k``).

    Example:
        >>> idx = pd.date_range("2025-01-01", periods=3, freq="10min")
        >>> len(weibull_series(idx, A=8.0, k=2.0, seed=1))
        3
    """
    rng = np.random.default_rng(seed)
    return pd.Series(A * rng.weibull(k, size=len(index)), index=index, name=name)


def direction_series(index, mean_dir: float, spread_deg: float, seed: int | None = None, name: str = "wd") -> pd.Series:
    """Wind directions from a von Mises distribution around ``mean_dir``.

    ``spread_deg`` is roughly the standard deviation in degrees (kappa = 1 / spread²).
    """
    rng = np.random.default_rng(seed)
    kappa = 1.0 / np.radians(spread_deg) ** 2
    values = np.degrees(rng.vonmises(np.radians(mean_dir), kappa, size=len(index))) % 360.0
    return pd.Series(values, index=index, name=name)
