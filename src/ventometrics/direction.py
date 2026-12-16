"""Wind direction statistics.

Directions are in degrees, meteorological convention (direction the wind comes from,
0 = north, clockwise). All functions accept numpy arrays, pandas Series and DataFrames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._utils import per_column

__all__ = [
    "wind_components",
    "components_to_direction",
    "mean_direction",
    "std_direction",
    "direction_difference",
    "sector_index",
    "sector_centres",
    "in_sector",
    "sector_statistics",
]

_YAMARTINO_C = 2.0 / np.sqrt(3.0) - 1.0


def wind_components(wdir, wspd=None):
    """Split direction (and optionally speed) into the components ``u`` and ``v``.

    ``u = wspd * sin(wdir)`` and ``v = wspd * cos(wdir)``. Without ``wspd`` the unit
    vector is returned. The pair is consistent with `components_to_direction`.

    Returns:
        Tuple ``(u, v)`` of the same type as the input.
    """
    rad = np.radians(wdir)
    scale = 1.0 if wspd is None else wspd
    return scale * np.sin(rad), scale * np.cos(rad)


def components_to_direction(u, v):
    """Direction in degrees [0, 360) from the components returned by `wind_components`."""
    return (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0


def mean_direction(wdir, wspd=None):
    """Vector mean of the wind direction.

    Without ``wspd`` the unit vectors are averaged, with ``wspd`` the wind vectors
    (speed weighted mean). NaN values are ignored.

    Returns:
        A float for 1D input, a Series per column for a DataFrame.

    Example:
        >>> round(mean_direction([350.0, 10.0]) % 360.0, 6)
        0.0
    """
    if not isinstance(wdir, (pd.Series, pd.DataFrame)):
        wdir = np.asarray(wdir, dtype=float)
    u, v = wind_components(wdir, wspd)
    if isinstance(u, (pd.Series, pd.DataFrame)):
        u_mean, v_mean = u.mean(), v.mean()
    else:
        u_mean = per_column(u, lambda x: float(np.mean(x)) if x.size else np.nan)
        v_mean = per_column(v, lambda x: float(np.mean(x)) if x.size else np.nan)
    result = components_to_direction(u_mean, v_mean)
    return float(result) if np.ndim(result) == 0 else result


def _yamartino(values: np.ndarray) -> float:
    if values.size == 0:
        return np.nan
    rad = np.radians(values)
    # Rotate into the frame of the mean direction and use 1 - cos(x) = 2 sin²(x/2).
    # Mathematically identical to 1 - (s² + c²), but without cancellation for small spreads.
    x = rad - np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())
    s = np.sin(x).mean()
    one_minus_c = (2.0 * np.sin(x / 2.0) ** 2).mean()
    eps2 = one_minus_c * (2.0 - one_minus_c) - s * s
    eps = np.sqrt(min(max(eps2, 0.0), 1.0))
    return float(np.degrees(np.arcsin(eps) * (1.0 + _YAMARTINO_C * eps**3)))


def std_direction(wdir):
    """Standard deviation of the wind direction after Yamartino (1984).

    Single pass estimate that handles the 0/360 wrap. NaN values are ignored.

    Reference:
        Yamartino, R. J. (1984): A comparison of several "single-pass" estimators of the
        standard deviation of wind direction. J. Climate Appl. Meteor. 23, 1362 to 1366.

    Returns:
        A float for 1D input, a Series per column for a DataFrame.
    """
    return per_column(wdir, _yamartino, name="std_direction")


def direction_difference(a, b):
    """Signed difference ``a - b`` wrapped to [-180, 180), for example for wind veer."""
    if not isinstance(a, (pd.Series, pd.DataFrame)):
        a = np.asarray(a, dtype=float)
    if not isinstance(b, (pd.Series, pd.DataFrame)):
        b = np.asarray(b, dtype=float)
    return (a - b + 180.0) % 360.0 - 180.0


def sector_index(wdir, n_sectors: int = 12):
    """Index of the direction sector (0 .. n_sectors - 1). Sector 0 is centred on north.

    NaN stays NaN, so the result is float.

    Example:
        >>> sector_index([0.0, 14.9, 15.0, 359.0], 12).tolist()
        [0.0, 0.0, 1.0, 0.0]
    """
    width = 360.0 / n_sectors
    if not isinstance(wdir, (pd.Series, pd.DataFrame)):
        wdir = np.asarray(wdir, dtype=float)
    return np.floor(((wdir + width / 2.0) % 360.0) / width)


def sector_centres(n_sectors: int = 12) -> np.ndarray:
    """Centre direction of each sector, matching `sector_index`."""
    return np.arange(n_sectors) * 360.0 / n_sectors


def in_sector(wdir, dir_from: float, dir_to: float):
    """True where the direction lies in the sector from ``dir_from`` (included) to ``dir_to`` (excluded).

    The sector runs clockwise and may wrap through north (for example 345 to 15). Use it to
    flag the dead band of a vane, a mast shadow sector or a disturbed sector. NaN gives False.

    Example:
        >>> in_sector([350.0, 10.0, 20.0, np.nan], 345.0, 15.0).tolist()
        [True, True, False, False]
    """
    if not isinstance(wdir, (pd.Series, pd.DataFrame)):
        wdir = np.asarray(wdir, dtype=float)
    d = wdir % 360.0
    lo, hi = dir_from % 360.0, dir_to % 360.0
    if lo == hi:
        return d == d  # full circle, False for NaN
    if lo < hi:
        return (d >= lo) & (d < hi)
    return (d >= lo) | (d < hi)


def sector_statistics(values, wdir, n_sectors: int = 12, stat: str = "mean") -> pd.DataFrame:
    """A statistic of one or more variables per direction sector, plus count and frequency.

    For example the mean wind speed, the mean turbulence intensity or the maximum gust per
    sector. Rows with a missing direction are left out, missing values are ignored.

    Args:
        values: Series, DataFrame or array (one column per variable), same length as ``wdir``.
        wdir: Wind direction.
        n_sectors: Number of sectors, sector 0 centred on north.
        stat: Any pandas aggregation name (``"mean"``, ``"median"``, ``"max"``, ``"std"``, ...).

    Returns:
        DataFrame indexed by the sector centre with one column per variable plus ``count``
        (rows with a valid direction) and ``frequency`` (share of those rows, sums to 1).
    """
    frame = values.to_frame() if isinstance(values, pd.Series) else pd.DataFrame(values)
    frame = frame.reset_index(drop=True)
    sector = pd.Series(np.asarray(sector_index(np.asarray(wdir, dtype=float), n_sectors)))
    if len(sector) != len(frame):
        raise ValueError("values and wdir must have the same length")
    valid = sector.notna()
    frame, sector = frame[valid], sector[valid].astype(int)
    grouped = frame.groupby(sector)
    out = grouped.agg(stat).reindex(range(n_sectors))
    count = grouped.size().reindex(range(n_sectors), fill_value=0)
    out["count"] = count.to_numpy()
    out["frequency"] = count.to_numpy() / max(int(count.sum()), 1)
    out.index = pd.Index(sector_centres(n_sectors), name="sector")
    return out
