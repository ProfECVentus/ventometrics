"""Site calibration: flow correction between the reference mast and the turbine position.

IEC 61400-12-3:2022 (and Annex C of IEC 61400-12-1 Ed. 1 2005 and Ed. 2 2017).

Two ways to build the correction:

- `correction_matrix`: Mean wind speed ratio ``V_turbine / V_reference`` per direction
  bin and, optionally, per shear bin (Method 1 of IEC 61400-12-3, 9.3). Without shear bins
  this is the direction only ratio method of Ed. 1.
- `regression_by_direction`: Linear regression per direction bin (the regression method).

Then `completeness` (criterion a), `correction_factor` (interpolation over shear),
`apply_correction`, `self_consistency` (clause 9.5) and
`change_in_correction` (u_coc, clause 11.3, Equation 10).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "shear_exponent_pair",
    "direction_bin",
    "shear_bin",
    "correction_matrix",
    "regression_by_direction",
    "completeness",
    "correction_factor",
    "apply_correction",
    "self_consistency",
    "change_in_correction",
]


def shear_exponent_pair(v_top, v_low, z_top: float, z_low: float):
    """Power law exponent from two heights: ``ln(v_top / v_low) / ln(z_top / z_low)``.

    Use two anemometers of the same mounting type, normally the side mounted anemometers near
    the top and near the lower tip height. Do not pair the top mounted anemometer with a side
    mounted one: the flow distortion of mast and booms differs between the two mountings, and
    the difference ends up in the shear exponent.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.asarray(v_top, dtype=float) / np.asarray(v_low, dtype=float)) / np.log(z_top / z_low)


def direction_bin(wdir, width: float = 10.0):
    """Lower edge of the direction bin ``[k * width, (k + 1) * width)``."""
    return np.floor((np.asarray(wdir, dtype=float) % 360.0) / width) * width


def shear_bin(alpha, width: float = 0.05):
    """Centre of the shear bin, bins centred on multiples of ``width``."""
    return np.round(np.floor(np.asarray(alpha, dtype=float) / width + 0.5) * width, 10)


def _frame(v_ref, v_turbine, wdir, alpha, dir_width, shear_width):
    df = pd.DataFrame(
        {
            "v_ref": np.asarray(v_ref, dtype=float),
            "v_tur": np.asarray(v_turbine, dtype=float),
            "wd": np.asarray(wdir, dtype=float),
        }
    )
    if alpha is not None:
        df["alpha"] = np.asarray(alpha, dtype=float)
    df = df.dropna()
    df = df[df["v_ref"] > 0]
    df["ratio"] = df["v_tur"] / df["v_ref"]
    df["dbin"] = direction_bin(df["wd"], dir_width)
    if alpha is not None:
        df["sbin"] = shear_bin(df["alpha"], shear_width)
    return df


def correction_matrix(
    v_ref, v_turbine, wdir, alpha=None, dir_width: float = 10.0, shear_width: float = 0.05, n_min: int = 3
):
    """Mean wind speed ratio per direction bin (and shear bin), the flow correction factors.

    Args:
        v_ref, v_turbine: Wind speed at the reference mast and at the turbine position.
        wdir: Wind direction at the reference mast.
        alpha: Shear exponent at the reference mast per record, for example from
            `shear_exponent_pair`. None bins by direction only.
        dir_width, shear_width: Bin widths.
        n_min: Cells with fewer records are left out of ``factors``. The default 3 is
            criterion b of IEC 61400-12-3. ``n_min=1`` keeps every cell with data, as in the
            MEASNET round robin. ``cells`` always lists every cell.

    Returns:
        ``(factors, counts, cells)``. With shear: ``factors`` and ``counts`` are DataFrames with the
        shear bin centre as index and the direction bin as columns. Without shear: Series per
        direction bin. ``cells`` lists every cell with ``factor``, ``n`` and ``std``.
    """
    df = _frame(v_ref, v_turbine, wdir, alpha, dir_width, shear_width)
    keys = ["dbin", "sbin"] if alpha is not None else ["dbin"]
    cells = df.groupby(keys)["ratio"].agg(factor="mean", n="count", std="std").reset_index()
    ok = cells[cells["n"] >= n_min]
    if alpha is None:
        return ok.set_index("dbin")["factor"], ok.set_index("dbin")["n"], cells
    return (
        ok.pivot(index="sbin", columns="dbin", values="factor"),
        ok.pivot(index="sbin", columns="dbin", values="n"),
        cells,
    )


def regression_by_direction(v_ref, v_turbine, wdir, dir_width: float = 10.0, n_min: int = 3) -> pd.DataFrame:
    """Linear regression ``V_turbine = slope * V_ref + offset`` per direction bin.

    Returns:
        DataFrame per direction bin with ``slope``, ``offset``, ``r2`` and ``n``.
    """
    df = _frame(v_ref, v_turbine, wdir, None, dir_width, None)
    rows = {}
    for d, g in df.groupby("dbin"):
        if len(g) < max(n_min, 2) or np.ptp(g["v_ref"]) == 0:
            continue
        slope, offset = np.polyfit(g["v_ref"], g["v_tur"], 1)
        r = np.corrcoef(g["v_ref"], g["v_tur"])[0, 1]
        rows[d] = {"slope": slope, "offset": offset, "r2": r**2, "n": len(g)}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("dbin")


def completeness(
    v_ref, wdir, dir_width: float = 10.0, v_split: float = 8.0, n_total: int = 144, n_half: int = 36
) -> pd.DataFrame:
    """Completion criterion a per direction bin: at least ``n_total`` records (24 h of 10 minute
    data) and at least ``n_half`` records (6 h) above and below ``v_split``.

    Returns:
        DataFrame per direction bin with ``n``, ``n_above``, ``n_below`` and ``complete``.
    """
    df = pd.DataFrame({"v": np.asarray(v_ref, dtype=float), "wd": np.asarray(wdir, dtype=float)}).dropna()
    df["dbin"] = direction_bin(df["wd"], dir_width)
    g = df.groupby("dbin")["v"]
    out = pd.DataFrame(
        {
            "n": g.size(),
            "n_above": g.apply(lambda v: int((v >= v_split).sum())),
            "n_below": g.apply(lambda v: int((v < v_split).sum())),
        }
    )
    out["complete"] = (out["n"] >= n_total) & (out["n_above"] >= n_half) & (out["n_below"] >= n_half)
    return out


def correction_factor(factors, dbin, alpha=None):
    """Correction factor of a direction bin, linear in shear between the shear bins with data.

    Outside the outermost shear bins the edge value is held. For a direction only correction
    (``factors`` a Series) ``alpha`` is not used.
    """
    if isinstance(factors, pd.Series):
        return np.full(np.shape(alpha) if alpha is not None else (), factors.loc[dbin], dtype=float)
    col = factors[dbin].dropna()
    return np.interp(alpha, col.index.to_numpy(dtype=float), col.to_numpy(dtype=float))


def apply_correction(factors, v_ref, wdir, alpha=None, dir_width: float = 10.0):
    """Predicted wind speed at the turbine position, ``F(direction, shear) * V_ref`` (Eq. 2).

    Records in direction bins without factors give NaN.
    """
    v = np.asarray(v_ref, dtype=float)
    d = direction_bin(wdir, dir_width)
    a = None if alpha is None else np.asarray(alpha, dtype=float)
    out = np.full(v.shape, np.nan)
    available = factors.index if isinstance(factors, pd.Series) else factors.columns
    for b in np.unique(d[np.isfinite(d)]):
        if b not in available:
            continue
        sel = d == b
        out[sel] = correction_factor(factors, b, None if a is None else a[sel]) * v[sel]
    return out


def self_consistency(factors, v_ref, v_turbine, wdir, alpha=None, dir_width: float = 10.0) -> pd.DataFrame:
    """Self consistency check (clause 9.5): residual ``V_pred - V_meas`` (Eq. 3) and
    ``sccp = V_pred / V_meas`` (Eq. 4), mean and standard deviation per direction bin."""
    pred = apply_correction(factors, v_ref, wdir, alpha, dir_width)
    meas = np.asarray(v_turbine, dtype=float)
    df = pd.DataFrame({"dbin": direction_bin(wdir, dir_width), "residual": pred - meas, "sccp": pred / meas}).dropna()
    return df.groupby("dbin").agg(["mean", "std"])


def change_in_correction(factors, v_ref, v_turbine, wdir, alpha=None, dir_width: float = 10.0) -> pd.DataFrame:
    """Uncertainty from the change in correction between neighbouring direction bins (Eq. 10).

    The corrections of the neighbouring bins ``j-1`` and ``j+1`` are applied to the data of bin
    ``j``: ``u_coc,j = mean over the neighbours of |1 - sccp| / (2 sqrt(3))``, at the edges of the
    measurement sector with the one existing neighbour.

    Returns:
        DataFrame per direction bin with ``sccp_lower``, ``sccp_upper`` and ``u_coc`` (fraction of
        the wind speed).
    """
    v = np.asarray(v_ref, dtype=float)
    meas = np.asarray(v_turbine, dtype=float)
    d = direction_bin(wdir, dir_width)
    a = None if alpha is None else np.asarray(alpha, dtype=float)
    bins = list(factors.index if isinstance(factors, pd.Series) else factors.columns)

    def sccp(src, dst):
        sel = d == dst
        pred = correction_factor(factors, src, None if a is None else a[sel]) * v[sel]
        return float(np.nanmean(pred / meas[sel]))

    rows = []
    for i, b in enumerate(bins):
        lo = sccp(bins[i - 1], b) if i > 0 else np.nan
        hi = sccp(bins[i + 1], b) if i < len(bins) - 1 else np.nan
        terms = [abs(1.0 - s) / (2.0 * np.sqrt(3.0)) for s in (lo, hi) if np.isfinite(s)]
        rows.append(
            {"dbin": b, "sccp_lower": lo, "sccp_upper": hi, "u_coc": float(np.mean(terms)) if terms else np.nan}
        )
    return pd.DataFrame(rows).set_index("dbin")
