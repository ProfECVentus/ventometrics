"""Vertical wind shear: power law and logarithmic law, overall, per sector and per time of day."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._utils import as_float_array
from .direction import sector_centres, sector_index

__all__ = [
    "shear_exponent",
    "extrapolate",
    "roughness_length",
    "extrapolate_log",
    "shear_by_sector",
    "shear_by_time_of_day",
]

_METHODS = ("mean", "pooled", "timeseries")


def _check(wspd, heights) -> tuple[np.ndarray, np.ndarray]:
    arr = as_float_array(wspd)
    heights = np.asarray(heights, dtype=float)
    if arr.ndim != 2 or heights.size < 2:
        raise ValueError("need 2D wind speed data and at least two heights")
    if arr.shape[1] != heights.size:
        raise ValueError(f"{arr.shape[1]} columns but {heights.size} heights")
    if np.any(heights <= 0):
        raise ValueError("heights must be positive")
    return arr, heights


def shear_exponent(wspd, heights, method: str = "mean"):
    """Power law shear exponent alpha from wind speeds at several heights.

    ``v(z) = v_ref * (z / z_ref) ** alpha``. The exponent is the slope of a straight line
    fitted to ln(v) over ln(z).

    Args:
        wspd: 2D data, one column per height (DataFrame or array).
        heights: Measurement heights in m, same order as the columns.
        method: ``"mean"`` fits the profile of the mean speeds. ``"pooled"`` fits all
            complete rows at once. ``"timeseries"`` returns one exponent per row.

    Returns:
        A float, or for ``"timeseries"`` a Series (DataFrame input) or array.
        Rows with missing or non positive speeds give NaN.

    Note:
        Take all heights from anemometers of the same mounting type, normally the side mounted
        ones. A top mounted anemometer sees less mast and boom distortion than side mounted
        anemometers, so mixing the two biases the exponent. For power performance tests the
        shear is measured with the side mounted anemometers (IEC 61400-12-1).
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    arr, heights = _check(wspd, heights)
    log_h = np.log(heights)

    if method == "mean":
        profile = np.nanmean(arr, axis=0)
        return float(np.polyfit(log_h, np.log(profile), 1)[0])

    valid = np.all(np.isfinite(arr) & (arr > 0), axis=1)
    if method == "pooled":
        rows = arr[valid]
        if rows.size == 0:
            return np.nan
        x = np.tile(log_h, rows.shape[0])
        return float(np.polyfit(x, np.log(rows).ravel(), 1)[0])

    # timeseries: vectorised least squares slope per row
    with np.errstate(invalid="ignore", divide="ignore"):
        log_v = np.log(np.where(valid[:, None], arr, np.nan))
    x = log_h - log_h.mean()
    y = log_v - log_v.mean(axis=1, keepdims=True)
    alpha = (y * x).sum(axis=1) / (x * x).sum()
    alpha[~valid] = np.nan
    if isinstance(wspd, pd.DataFrame):
        return pd.Series(alpha, index=wspd.index, name="alpha")
    return alpha


def extrapolate(wspd, from_height: float, to_height: float, alpha):
    """Move wind speed from one height to another with the power law."""
    return wspd * (to_height / from_height) ** alpha


def _z0_from_line(slope, intercept):
    """z0 from the straight line ``v = slope * ln(z) + intercept`` (NaN unless slope > 0)."""
    slope = np.asarray(slope, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        z0 = np.exp(-np.asarray(intercept, dtype=float) / slope)
    return np.where(slope > 0, z0, np.nan)


def roughness_length(wspd, heights, method: str = "mean"):
    """Roughness length z0 of the logarithmic wind profile ``v(z) = (u* / kappa) * ln(z / z0)``.

    A straight line ``v = c * ln(z) + d`` is fitted (the heights are exact, the speeds carry
    the scatter), then ``z0 = exp(-d / c)``. Neutral stratification is assumed, so z0 here is
    an effective value that also contains stability effects.

    Args:
        wspd: 2D data, one column per height.
        heights: Measurement heights in m.
        method: ``"mean"``, ``"pooled"`` or ``"timeseries"`` as in `shear_exponent`.

    Returns:
        z0 in m as float, or per row for ``"timeseries"``. NaN where the profile does not
        increase with height.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    arr, heights = _check(wspd, heights)
    log_h = np.log(heights)

    if method == "mean":
        slope, intercept = np.polyfit(log_h, np.nanmean(arr, axis=0), 1)
        return float(_z0_from_line(slope, intercept))

    valid = np.all(np.isfinite(arr), axis=1)
    if method == "pooled":
        rows = arr[valid]
        if rows.size == 0:
            return np.nan
        slope, intercept = np.polyfit(np.tile(log_h, rows.shape[0]), rows.ravel(), 1)
        return float(_z0_from_line(slope, intercept))

    v = np.where(valid[:, None], arr, np.nan)
    x = log_h - log_h.mean()
    v_mean = v.mean(axis=1)
    slope = ((v - v_mean[:, None]) * x).sum(axis=1) / (x * x).sum()
    z0 = _z0_from_line(slope, v_mean - slope * log_h.mean())
    z0[~valid] = np.nan
    if isinstance(wspd, pd.DataFrame):
        return pd.Series(z0, index=wspd.index, name="z0")
    return z0


def extrapolate_log(wspd, from_height: float, to_height: float, z0):
    """Move wind speed from one height to another with the logarithmic law."""
    return wspd * np.log(to_height / z0) / np.log(from_height / z0)


def _fit(arr: np.ndarray, heights: np.ndarray, law: str) -> float:
    if arr.shape[0] == 0:
        return np.nan
    if law == "power":
        return shear_exponent(arr, heights, "mean")
    return roughness_length(arr, heights, "mean")


def _complete_rows(wspd, heights, min_speed: float, law: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if law not in ("power", "log"):
        raise ValueError("law must be 'power' or 'log'")
    arr, heights = _check(wspd, heights)
    keep = np.all(np.isfinite(arr), axis=1) & np.all(arr >= max(min_speed, np.finfo(float).tiny), axis=1)
    return arr, heights, keep


def shear_by_sector(wspd, heights, wdir, n_sectors: int = 12, law: str = "power", min_speed: float = 3.0):
    """Shear per direction sector from the mean profile of each sector.

    Only rows where all heights are valid and at least ``min_speed`` are used, so every
    sector profile is built from the same time steps at all heights.

    Args:
        wspd: 2D data, one column per height.
        heights: Measurement heights in m.
        wdir: Wind direction (one series, usually from the top vane).
        n_sectors: Number of sectors, sector 0 centred on north.
        law: ``"power"`` (result column ``alpha``) or ``"log"`` (result column ``z0``).
        min_speed: Lower limit for every height.

    Returns:
        DataFrame indexed by the sector centre with ``alpha`` or ``z0`` and ``count``.
    """
    arr, heights, keep = _complete_rows(wspd, heights, min_speed, law)
    d = np.asarray(wdir, dtype=float)
    if d.shape[0] != arr.shape[0]:
        raise ValueError("wspd and wdir must have the same number of rows")
    keep &= np.isfinite(d)
    sector = np.full(d.shape, -1)
    sector[keep] = np.asarray(sector_index(d[keep], n_sectors), dtype=int)
    name = "alpha" if law == "power" else "z0"
    rows = [{name: _fit(arr[sector == i], heights, law), "count": int(np.sum(sector == i))} for i in range(n_sectors)]
    return pd.DataFrame(rows, index=pd.Index(sector_centres(n_sectors), name="sector"))


def shear_by_time_of_day(
    wspd: pd.DataFrame, heights, law: str = "power", by_month: bool = False, min_speed: float = 3.0
):
    """Shear per hour of the day, optionally per calendar month (diurnal cycle of stability).

    Args:
        wspd: DataFrame with a DatetimeIndex, one column per height.
        heights: Measurement heights in m.
        law: ``"power"`` or ``"log"``.
        by_month: Return a 12 x 24 table (month x hour) instead of 24 values.
        min_speed: Lower limit for every height.

    Returns:
        Series indexed by hour, or DataFrame month x hour.
    """
    if not isinstance(wspd.index, pd.DatetimeIndex):
        raise TypeError("wspd must have a pandas DatetimeIndex")
    arr, heights, keep = _complete_rows(wspd, heights, min_speed, law)
    hours = wspd.index.hour.to_numpy()
    months = wspd.index.month.to_numpy()
    if not by_month:
        values = [_fit(arr[keep & (hours == h)], heights, law) for h in range(24)]
        return pd.Series(values, index=pd.Index(range(24), name="hour"), name="alpha" if law == "power" else "z0")
    table = [[_fit(arr[keep & (months == m) & (hours == h)], heights, law) for h in range(24)] for m in range(1, 13)]
    return pd.DataFrame(table, index=pd.Index(range(1, 13), name="month"), columns=pd.Index(range(24), name="hour"))
