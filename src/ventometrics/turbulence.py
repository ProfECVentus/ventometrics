"""Turbulence intensity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .direction import sector_centres, sector_index
from .timeseries import month_hour_table

__all__ = ["turbulence_intensity", "ti_by_speed_bin", "ti_by_sector", "ti_month_hour"]


def turbulence_intensity(ws_mean, ws_std, min_speed: float = 0.0):
    """Turbulence intensity ``sigma / v`` per sample. Below ``min_speed`` the result is NaN."""
    ti = ws_std / ws_mean
    if isinstance(ti, (pd.Series, pd.DataFrame)):
        return ti.where(ws_mean >= max(min_speed, np.finfo(float).tiny))
    return np.where(np.asarray(ws_mean) >= max(min_speed, np.finfo(float).tiny), ti, np.nan)


def ti_by_speed_bin(ws_mean, ws_std, bin_width: float = 1.0, min_count: int = 1) -> pd.DataFrame:
    """Turbulence statistics per wind speed bin (bins centred on multiples of ``bin_width``).

    Returns:
        DataFrame indexed by the bin centre with ``ti_mean``, ``ti_std``, ``count`` and
        ``ti_representative`` (= ``mean(sigma) + 1.28 * std(sigma)`` divided by the bin
        centre, the representative value of IEC 61400-1, 90 % quantile under a normal
        assumption).
    """
    df = pd.DataFrame({"v": np.asarray(ws_mean, dtype=float), "s": np.asarray(ws_std, dtype=float)}).dropna()
    df = df[df["v"] > 0]
    df["ti"] = df["s"] / df["v"]
    df["bin"] = np.round(df["v"] / bin_width) * bin_width
    g = df.groupby("bin")
    sigma_mean, sigma_std = g["s"].mean(), g["s"].std()
    centres = sigma_mean.index.to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        representative = np.where(centres > 0, (sigma_mean + 1.28 * sigma_std) / centres, np.nan)
    out = pd.DataFrame(
        {
            "ti_mean": g["ti"].mean(),
            "ti_std": g["ti"].std(),
            "count": g["ti"].size(),
            "ti_representative": representative,
        }
    )
    return out[out["count"] >= min_count].rename_axis("ws_bin")


def ti_by_sector(
    ws_mean,
    ws_std,
    wdir,
    n_sectors: int = 12,
    min_speed: float = 3.0,
    ref_speed: float = 15.0,
    ref_bin_width: float = 1.0,
) -> pd.DataFrame:
    """Turbulence intensity per direction sector.

    Args:
        ws_mean, ws_std: Mean wind speed and its standard deviation per interval.
        wdir: Wind direction per interval.
        n_sectors: Number of sectors, sector 0 centred on north.
        min_speed: Intervals with a lower mean speed are left out (TI is not meaningful at
            low speeds).
        ref_speed: Speed for the representative TI per sector (IEC 61400-1 uses 15 m/s).
        ref_bin_width: Width of the speed bin around ``ref_speed``.

    Returns:
        DataFrame indexed by the sector centre with ``ti_mean``, ``ti_std``, ``ti_p90``
        (90 % quantile of the TI), ``count``, and for the bin around ``ref_speed``
        ``ti_representative`` (``(mean(sigma) + 1.28 * std(sigma)) / ref_speed``) and
        ``count_ref``. Sectors without data have NaN and count 0.
    """
    df = pd.DataFrame(
        {
            "v": np.asarray(ws_mean, dtype=float),
            "s": np.asarray(ws_std, dtype=float),
            "d": np.asarray(wdir, dtype=float),
        }
    ).dropna()
    df = df[df["v"] >= max(min_speed, np.finfo(float).tiny)]
    df["ti"] = df["s"] / df["v"]
    df["sector"] = np.asarray(sector_index(df["d"].to_numpy(), n_sectors), dtype=int)
    g = df.groupby("sector")["ti"]
    out = pd.DataFrame({"ti_mean": g.mean(), "ti_std": g.std(), "ti_p90": g.quantile(0.9), "count": g.size()})
    ref = df[(df["v"] >= ref_speed - ref_bin_width / 2.0) & (df["v"] < ref_speed + ref_bin_width / 2.0)]
    gr = ref.groupby("sector")["s"]
    out["ti_representative"] = (gr.mean() + 1.28 * gr.std()) / ref_speed
    out["count_ref"] = gr.size()
    out = out.reindex(range(n_sectors))
    out[["count", "count_ref"]] = out[["count", "count_ref"]].fillna(0).astype(int)
    out.index = pd.Index(sector_centres(n_sectors), name="sector")
    return out


def ti_month_hour(ws_mean: pd.Series, ws_std: pd.Series, min_speed: float = 3.0, stat: str = "mean") -> pd.DataFrame:
    """12 x 24 table of the turbulence intensity per calendar month and hour of day.

    Intervals with a mean speed below ``min_speed`` are left out. Both inputs need the same
    DatetimeIndex.
    """
    ti = turbulence_intensity(ws_mean, ws_std, min_speed=min_speed)
    return month_hour_table(ti.dropna(), stat)
