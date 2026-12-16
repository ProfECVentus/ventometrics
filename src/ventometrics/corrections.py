"""Corrections of measured data: recalibration, linear corrections and direction offsets.

Every function returns a corrected copy and leaves its input unchanged. With ``periods`` a
correction applies only to part of the time series, for example from the day a sensor was
exchanged or until a vane was realigned. ``periods`` is one ``(start, end)`` pair or a list
of pairs, ``start`` included, ``end`` not, either may be None for an open end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._utils import period_mask

__all__ = ["recalibrate", "apply_linear", "offset_direction"]


def _apply(values, func, periods):
    """Apply ``func`` to ``values`` inside ``periods`` and return a copy of the same type."""
    if periods is not None and not isinstance(values, (pd.Series, pd.DataFrame)):
        raise TypeError("periods need a Series or DataFrame with a DatetimeIndex")
    if isinstance(values, (pd.Series, pd.DataFrame)):
        out = values.astype(float).copy()
        mask = period_mask(out.index, periods) if periods is not None else np.ones(len(out), dtype=bool)
        out.loc[mask] = func(out.loc[mask])
        return out
    return func(np.asarray(values, dtype=float))


def recalibrate(wspd, old_slope: float, old_offset: float, new_slope: float, new_offset: float, periods=None):
    """Replace the calibration of an anemometer.

    The logger applied ``v = old_slope * f + old_offset`` to the raw signal ``f`` (usually a
    frequency in Hz). This function recovers ``f`` and applies the new calibration
    ``v' = new_slope * f + new_offset``. Typical uses: the logger was set with a generic or
    wrong calibration, or the sensor was exchanged and the logger not updated.

    Args:
        wspd: Wind speed as array, Series or DataFrame.
        old_slope, old_offset: Calibration set in the logger.
        new_slope, new_offset: Correct calibration (for example from the calibration certificate).
        periods: Time periods the correction applies to (needs a DatetimeIndex). Default: all.

    Example:
        >>> recalibrate([10.0], 0.765, 0.35, 0.770, 0.30).round(4).tolist()
        [10.0131]
    """
    if old_slope == 0:
        raise ValueError("old_slope must not be 0")
    return _apply(wspd, lambda v: new_slope * (v - old_offset) / old_slope + new_offset, periods)


def apply_linear(values, slope: float = 1.0, offset: float = 0.0, periods=None):
    """Linear correction ``v' = slope * v + offset``, for example a scale factor or a site specific correction."""
    return _apply(values, lambda v: slope * v + offset, periods)


def offset_direction(wdir, offset: float, periods=None):
    """Add a constant offset to wind directions and wrap the result to [0, 360).

    Use it for a vane that is not aligned to north (``offset`` = true minus logged
    direction), a boom orientation error, or a magnetic declination. NaN stays NaN.

    Example:
        >>> offset_direction([350.0, 10.0], 20.0).tolist()
        [10.0, 30.0]
    """
    return _apply(wdir, lambda d: (d + offset) % 360.0, periods)
