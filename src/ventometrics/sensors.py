"""Two sensors at one height: mast shadow analysis and combination of booms.

Booms are described by their direction (degrees, where the boom points from the mast). A
sensor is in the mast shadow when the wind comes from the opposite side, that is from the
boom direction plus 180 degrees.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .direction import direction_difference, sector_centres, sector_index

__all__ = ["sector_ratio", "selective_average", "combine_by_direction", "in_shadow"]


def in_shadow(wdir, boom_direction: float, sector_width: float = 60.0):
    """True where a sensor on a boom pointing to ``boom_direction`` is in the mast shadow.

    The shadow sector is ``sector_width`` degrees wide and centred on the direction
    opposite the boom. NaN directions give False.
    """
    diff = direction_difference(wdir, boom_direction + 180.0)
    return np.abs(diff) < sector_width / 2.0


def sector_ratio(wspd_1, wspd_2, wdir, n_sectors: int = 72, min_speed: float = 3.0) -> pd.DataFrame:
    """Ratio ``wspd_2 / wspd_1`` per direction sector, the classic mast shadow plot.

    Only samples where both speeds are at least ``min_speed`` and the direction is valid are
    used. With booms on opposite sides, the ratio shows a peak and a dip in the two shadow
    sectors, and the sectors in between show the relative calibration of the sensors.

    Returns:
        DataFrame indexed by the sector centre (degrees) with ``ratio_mean``, ``ratio_median``,
        ``ratio_std`` and ``count``. Sectors without data are included with NaN and count 0.
    """
    df = pd.DataFrame(
        {
            "v1": np.asarray(wspd_1, dtype=float),
            "v2": np.asarray(wspd_2, dtype=float),
            "d": np.asarray(wdir, dtype=float),
        }
    ).dropna()
    df = df[(df["v1"] >= min_speed) & (df["v2"] >= min_speed)]
    df["ratio"] = df["v2"] / df["v1"]
    df["sector"] = np.asarray(sector_index(df["d"].to_numpy(), n_sectors), dtype=int)
    g = df.groupby("sector")["ratio"]
    out = pd.DataFrame(
        {"ratio_mean": g.mean(), "ratio_median": g.median(), "ratio_std": g.std(), "count": g.size()}
    ).reindex(range(n_sectors))
    out["count"] = out["count"].fillna(0).astype(int)
    out.index = pd.Index(sector_centres(n_sectors), name="sector")
    return out


def selective_average(wspd_1, wspd_2, wdir, boom_dir_1: float, boom_dir_2: float, sector_width: float = 60.0):
    """Average two anemometers at one height, leaving out the one in the mast shadow.

    - Neither sensor shadowed: mean of both.
    - One sensor shadowed: the other one.
    - One value missing: the other one.
    - Both shadowed (booms too close together): mean of both.

    Args:
        wspd_1, wspd_2: Wind speeds of the two sensors (same index).
        wdir: Wind direction.
        boom_dir_1, boom_dir_2: Boom directions in degrees.
        sector_width: Width of each shadow sector in degrees.

    Returns:
        Series (or array) of the combined wind speed.
    """
    v1 = np.asarray(wspd_1, dtype=float)
    v2 = np.asarray(wspd_2, dtype=float)
    d = np.asarray(wdir, dtype=float)
    s1 = np.asarray(in_shadow(d, boom_dir_1, sector_width))
    s2 = np.asarray(in_shadow(d, boom_dir_2, sector_width))
    use_1 = ~np.isnan(v1) & ~(s1 & ~s2 & ~np.isnan(v2))
    use_2 = ~np.isnan(v2) & ~(s2 & ~s1 & ~np.isnan(v1))
    total = np.where(use_1, v1, 0.0) + np.where(use_2, v2, 0.0)
    count = use_1.astype(int) + use_2.astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.where(count > 0, total / count, np.nan)
    if isinstance(wspd_1, pd.Series):
        return pd.Series(result, index=wspd_1.index, name=wspd_1.name)
    return result


def combine_by_direction(primary, secondary, wdir, secondary_direction: float, half_width: float = 90.0):
    """Choose between two sensors depending on the wind direction.

    Where the wind comes from within ``half_width`` degrees of ``secondary_direction`` the
    secondary sensor is used, otherwise the primary sensor. See `selective_average`
    for averaging both instead.
    """
    use_secondary = np.abs(direction_difference(wdir, secondary_direction)) < half_width
    return primary.where(~use_secondary, secondary)
