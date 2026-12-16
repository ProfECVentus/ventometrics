"""Small helpers shared by the modules (not part of the public API)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def as_float_array(data) -> np.ndarray:
    """Return data as a float numpy array (Series, DataFrame, list or array)."""
    if isinstance(data, (pd.Series, pd.DataFrame)):
        return data.to_numpy(dtype=float)
    return np.asarray(data, dtype=float)


def drop_nan(values: np.ndarray) -> np.ndarray:
    """Return values without NaN."""
    return values[~np.isnan(values)]


def per_column(data, func: Callable[[np.ndarray], float], name: str | None = None):
    """Apply ``func`` to each column of ``data`` with NaN removed.

    Returns a float for 1D input, a Series (index = column names) for a DataFrame and
    a 1D array for a 2D numpy array.
    """
    if isinstance(data, pd.DataFrame):
        return pd.Series(
            {col: func(drop_nan(data[col].to_numpy(dtype=float))) for col in data.columns},
            name=name,
            dtype=float,
        )
    arr = as_float_array(data)
    if arr.ndim == 1:
        return func(drop_nan(arr))
    if arr.ndim == 2:
        return np.array([func(drop_nan(arr[:, i])) for i in range(arr.shape[1])])
    raise ValueError(f"expected 1D or 2D data, got {arr.ndim}D")


def infer_freq(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Sampling interval of a time index (the most common step between timestamps)."""
    if len(index) < 2:
        raise ValueError("need at least two timestamps to infer the sampling interval")
    steps = pd.Series(index.sort_values()).diff().dropna()
    return steps.mode().iloc[0]


def require_datetime_index(data) -> None:
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("data must have a pandas DatetimeIndex")


def period_mask(index: pd.DatetimeIndex, periods=None) -> np.ndarray:
    """Boolean mask of the timestamps that fall into the given periods.

    ``periods`` is None (all timestamps), one ``(start, end)`` pair or a list of pairs.
    ``start`` is included, ``end`` is not. Either may be None for an open end.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("data must have a pandas DatetimeIndex")
    if periods is None:
        return np.ones(len(index), dtype=bool)
    if isinstance(periods, tuple) and len(periods) == 2 and not isinstance(periods[0], (tuple, list)):
        periods = [periods]
    mask = np.zeros(len(index), dtype=bool)
    for item in periods:
        if len(item) != 2:
            raise ValueError(f"each period needs (start, end), got {item!r}")
        start, end = item
        sel = np.ones(len(index), dtype=bool)
        if start is not None:
            sel &= index >= _as_timestamp(start, index)
        if end is not None:
            sel &= index < _as_timestamp(end, index)
        mask |= sel
    return mask


def _as_timestamp(value, index: pd.DatetimeIndex) -> pd.Timestamp:
    """Timestamp in the time zone of ``index`` (a naive value is read in that zone)."""
    ts = pd.Timestamp(value)
    if index.tz is not None and ts.tzinfo is None:
        return ts.tz_localize(index.tz)
    return ts
