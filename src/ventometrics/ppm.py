"""Power performance tools after IEC 61400-12-1 (rotor equivalent wind speed, method of bins)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

__all__ = [
    "rews_weights",
    "rotor_equivalent_wind_speed",
    "normalise_to_density",
    "power_coefficient",
    "apply_sector_correction",
    "binned_power_curve",
]


def _segment_area(z: np.ndarray, radius: float) -> np.ndarray:
    """Area of the rotor disc below height ``z`` relative to the hub, plus a constant."""
    z = np.clip(z, -radius, radius)
    return z * np.sqrt(np.clip(radius**2 - z**2, 0.0, None)) + radius**2 * np.arcsin(np.clip(z / radius, -1.0, 1.0))


def rews_weights(heights, hub_height: float, diameter: float) -> np.ndarray:
    """Area weights of the measurement heights for the rotor equivalent wind speed.

    Each height represents the horizontal rotor slice between the midpoints to its
    neighbours. The top and bottom slice extend to the rotor tips.

    Returns:
        Weights in the order of ``heights``. They sum to 1.
    """
    heights = np.asarray(heights, dtype=float)
    radius = diameter / 2.0
    order = np.argsort(heights)[::-1]
    h = heights[order]
    bounds = np.concatenate(([hub_height + radius], (h[:-1] + h[1:]) / 2.0, [hub_height - radius]))
    g = _segment_area(bounds - hub_height, radius)
    weights_sorted = (g[:-1] - g[1:]) / (np.pi * radius**2)
    weights = np.empty_like(weights_sorted)
    weights[order] = weights_sorted
    return weights


def rotor_equivalent_wind_speed(wspd, weights, veer_deg=None):
    """Rotor equivalent wind speed ``(sum w_i * (v_i * cos(phi_i))³) ** (1/3)``.

    Args:
        wspd: DataFrame or 2D array, one column per height, same order as ``weights``.
        weights: From `rews_weights`.
        veer_deg: Optional direction difference to hub height in degrees, same shape as ``wspd``.
    """
    weights = np.asarray(weights, dtype=float)
    v = wspd if veer_deg is None else wspd * np.cos(np.radians(veer_deg))
    if isinstance(v, pd.DataFrame):
        return (v.pow(3).mul(weights, axis=1)).sum(axis=1, min_count=len(weights)) ** (1.0 / 3.0)
    return (np.asarray(v, dtype=float) ** 3 @ weights) ** (1.0 / 3.0)


def normalise_to_density(wspd, rho, rho_ref: float = 1.225):
    """Wind speed normalised to a reference air density, ``v * (rho / rho_ref) ** (1/3)``."""
    return wspd * (rho / rho_ref) ** (1.0 / 3.0)


def power_coefficient(power_w, wspd, rho, diameter: float):
    """Power coefficient ``Cp = P / (0.5 * rho * A * v³)`` with power in W."""
    area = np.pi * diameter**2 / 4.0
    return power_w / (0.5 * rho * area * wspd**3)


def apply_sector_correction(wspd: pd.Series, wdir: pd.Series, sectors) -> pd.Series:
    """Apply sector wise linear corrections ``v' = slope * v + offset`` (for example a site calibration).

    Args:
        wspd: Wind speed.
        wdir: Wind direction, same index as ``wspd``.
        sectors: Iterable (or dict values) of ``(dir_from, dir_to, slope, offset)``. ``dir_from``
            is included, ``dir_to`` is not. A sector may wrap through north (for example 345 to 15).

    Returns:
        A corrected copy. Values outside all sectors are unchanged.
    """
    items: Iterable = sectors.values() if isinstance(sectors, Mapping) else sectors
    out = wspd.astype(float).copy()
    d = wdir % 360.0
    for item in items:
        if len(item) != 4:
            raise ValueError(f"each sector needs (dir_from, dir_to, slope, offset), got {item!r}")
        lo, hi, slope, offset = item
        lo, hi = lo % 360.0, hi % 360.0
        mask = (d >= lo) & (d < hi) if lo < hi else (d >= lo) | (d < hi)
        out[mask] = wspd[mask] * slope + offset
    return out


def binned_power_curve(wspd, power, bin_width: float = 0.5, min_count: int = 1) -> pd.DataFrame:
    """Method of bins: bins centred on multiples of ``bin_width``.

    Returns:
        DataFrame indexed by the bin centre with ``ws_mean``, ``power_mean``, ``power_std`` and ``count``.
    """
    df = pd.DataFrame({"ws": np.asarray(wspd, dtype=float), "p": np.asarray(power, dtype=float)}).dropna()
    df["bin"] = np.round(df["ws"] / bin_width) * bin_width
    out = df.groupby("bin").agg(
        ws_mean=("ws", "mean"), power_mean=("p", "mean"), power_std=("p", "std"), count=("p", "size")
    )
    return out[out["count"] >= min_count].rename_axis("ws_bin")
