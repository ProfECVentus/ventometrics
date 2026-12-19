"""Power performance tools after IEC 61400-12-1 (rotor equivalent wind speed, method of bins).

Rotor equivalent wind speed (REWS): clause numbers and equations are the same in Ed. 2 (2017)
and Ed. 3 (2022). Measurement heights 7.2.6 and 7.2.8, definition 9.1.3.2 (Equations (5) to
(8)), with wind veer Annex Q, Equation (Q.1). The uncertainty components are ``u_REWS,shear`` and
``u_REWS,veer`` (E.8, `ventometrics.budget`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd

__all__ = [
    "check_rews_heights",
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


def check_rews_heights(heights, hub_height: float, diameter: float) -> dict:
    """Check measurement heights against the minimum of IEC 61400-12-1, 7.2.8 (2017 and 2022).

    7.2.8 requires at least three heights over the rotor swept area, at least one above hub
    height, and as a minimum:

    a) hub height ± 1,0 %;
    b) one between ``H - R`` and ``H - 2/3 R``;
    c) one between ``H + 2/3 R`` and ``H + R``.

    Args:
        heights: Measurement heights in m.
        hub_height: H in m.
        diameter: Rotor diameter in m (R = diameter / 2).

    Returns:
        ``n_in_rotor`` (heights inside ``H ± R``), and the booleans ``at_least_three``,
        ``above_hub``, ``hub`` (a), ``lower`` (b), ``upper`` (c) and ``ok`` (all of them).

    Example:
        >>> check_rews_heights([116, 100, 80, 60, 40], hub_height=80, diameter=100)["ok"]
        True
        >>> check_rews_heights([80, 60, 40], hub_height=80, diameter=100)["ok"]
        False
    """
    z = np.asarray(heights, dtype=float)
    h, r = float(hub_height), diameter / 2.0
    inside = (z >= h - r) & (z <= h + r)
    out = {
        "n_in_rotor": int(inside.sum()),
        "at_least_three": bool(inside.sum() >= 3),
        "above_hub": bool(np.any(inside & (z > h * 1.01))),
        "hub": bool(np.any(np.abs(z - h) <= 0.01 * h)),
        "lower": bool(np.any((z >= h - r) & (z <= h - 2 * r / 3))),
        "upper": bool(np.any((z >= h + 2 * r / 3) & (z <= h + r))),
    }
    out["ok"] = all(v for k, v in out.items() if k != "n_in_rotor")
    return out


def rews_weights(heights, hub_height: float, diameter: float) -> np.ndarray:
    """Segment weights ``A_i / A`` of the measurement heights, IEC 61400-12-1, 9.1.3.2.

    Each height represents the horizontal rotor segment between the midpoints to its
    neighbours ("the horizontal separation line between two segments lies in the middle of
    two measurement points"). The top and bottom segments extend to the rotor tips
    ``H ± R``. The areas follow Equations (6) to (8) (rotor width ``c(z)`` integrated with
    ``g(z)``), identical in Ed. 2 and Ed. 3. A height outside the rotor gets weight 0.

    9.1.3.2 needs at least three heights; check them with `check_rews_heights`.

    Returns:
        Weights in the order of ``heights``. They sum to 1.

    Example:
        Table 3 of IEC 61400-12-1:2022 (H = 80 m, D = 100 m):

        >>> w = rews_weights([116, 100, 80, 60, 40], hub_height=80, diameter=100)
        >>> tuple(round(100 * float(x), 1) for x in w)
        (16.3, 21.0, 25.3, 23.1, 14.2)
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

    Without veer this is IEC 61400-12-1, 9.1.3.2, Equation (5), with veer Annex Q,
    Equation (Q.1) (same numbering in Ed. 2 and Ed. 3). A record with a missing height gives
    NaN (DataFrame input).

    Args:
        wspd: DataFrame or 2D array, one column per height, same order as ``weights``.
        weights: From `rews_weights`.
        veer_deg: Optional direction difference to hub height in degrees (``phi_i`` of
            (Q.1)), same shape as ``wspd``.

    Example:
        Table 3 of IEC 61400-12-1:2022, one 10 minute profile, REWS 9,38 m/s:

        >>> w = rews_weights([116, 100, 80, 60, 40], hub_height=80, diameter=100)
        >>> v = np.array([[11.46, 10.43, 9.24, 7.81, 6.05]])
        >>> round(float(rotor_equivalent_wind_speed(v, w)[0]), 2)
        9.38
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
