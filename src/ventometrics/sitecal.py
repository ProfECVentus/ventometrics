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

Quality checks of the result:

- `kfold_uncertainty`: Category A uncertainty by k-fold cross validation (10.1.1, 10.1.2,
  Equations 5 to 7).
- `cumulative_self_consistency` and `convergence_check`: Convergence of the self-consistency
  parameter per direction bin (11.1).

All functions expect the records in time order: the folds and the cumulative averages follow
the order of the input.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    "KFoldResult",
    "kfold_uncertainty",
    "cumulative_self_consistency",
    "convergence_check",
]

_MOUNTINGS = ("side", "top")


def shear_exponent_pair(v_top, v_low, z_top: float, z_low: float, *, mounting: tuple[str, str] | None = None):
    """Power law exponent from two heights: ``ln(v_top / v_low) / ln(z_top / z_low)``.

    Use two anemometers of the same mounting type, normally the side mounted anemometers near
    the top and near the lower tip height. Do not pair the top mounted anemometer with a side
    mounted one: the flow distortion of mast and booms differs between the two mountings, and
    the difference ends up in the shear exponent.

    Args:
        v_top, v_low: Wind speed at the upper and the lower height.
        z_top, z_low: The two heights, m.
        mounting: Mounting of the two anemometers, ``("side", "side")`` in the normal case.
            When given, the function refuses a top mounted anemometer and two different
            mountings with a ValueError. Pass it in every evaluation, so a wrong column
            choice stops the calculation instead of going into the site calibration.

    Example:
        >>> round(float(shear_exponent_pair(8.0, 7.0, 78.0, 40.0, mounting=("side", "side"))), 4)
        0.1999
    """
    if mounting is not None:
        m = tuple(str(x).lower() for x in mounting)
        if len(m) != 2 or any(x not in _MOUNTINGS for x in m):
            raise ValueError(f"mounting must be two of {_MOUNTINGS}, got {mounting!r}")
        if "top" in m:
            raise ValueError(
                "shear exponent from a top mounted anemometer: use the side mounted anemometers near the top "
                "and the lower tip height"
            )
        if m[0] != m[1]:  # pragma: no cover - unreachable with the two allowed values, kept for new types
            raise ValueError("the two anemometers have different mountings")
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


# --- quality checks (IEC 61400-12-3:2022 10.1 and 11.1) ------------------------------------------


@dataclass(frozen=True)
class KFoldResult:
    """Result of `kfold_uncertainty`.

    Attributes:
        s_sc: Category A standard uncertainty of the site calibration, Equation (5), m/s.
            Symbol ``s_VT`` in 10.1.1, ``s_sc`` in Equation (8) after Corrigendum 1 (2025).
        folds: One row per fold with ``start`` and ``stop`` (positions in the input),
            ``n`` (records with a prediction), ``n_params``, ``f``, ``residual_mean``,
            ``d_std`` (Equation 6), ``sccp_mean``, ``sccp_std`` and ``s`` (Equation 7).
        by_direction: Only with ``per_direction=True``: the same per fold and direction bin,
            plus ``s_sc`` per direction bin in ``by_direction.attrs["s_sc"]``.
    """

    s_sc: float
    folds: pd.DataFrame
    by_direction: pd.DataFrame | None = None


def _fit(df, alpha, method, dir_width, shear_width, n_min):
    """Train a correction on ``df``. Returns a predict function and the number of parameters."""
    if method == "regression":
        reg = regression_by_direction(df["v_ref"], df["v_tur"], df["wd"], dir_width, n_min)

        def predict(g):
            s = reg.reindex(direction_bin(g["wd"], dir_width))
            return s["slope"].to_numpy() * g["v_ref"].to_numpy() + s["offset"].to_numpy()

        return predict, {d: 2 for d in reg.index}
    factors, _, _ = correction_matrix(
        df["v_ref"], df["v_tur"], df["wd"], df["alpha"] if alpha else None, dir_width, shear_width, n_min
    )

    def predict(g):
        return apply_correction(factors, g["v_ref"], g["wd"], g["alpha"] if alpha else None, dir_width)

    if alpha:
        return predict, {d: int(factors[d].notna().sum()) for d in factors.columns}
    return predict, {d: 1 for d in factors.index}


def _fold_stats(res, sccp, n_params):
    n = int(res.size)
    f = n - n_params
    d_std = float(np.std(res, ddof=1)) if n > 1 else np.nan
    s = d_std * np.sqrt((n - 1) / (f * n)) if f > 0 and n > 1 else np.nan
    return {
        "n": n,
        "n_params": n_params,
        "f": f,
        "residual_mean": float(np.mean(res)) if n else np.nan,
        "d_std": d_std,
        "sccp_mean": float(np.mean(sccp)) if n else np.nan,
        "sccp_std": float(np.std(sccp, ddof=1)) if n > 1 else np.nan,
        "s": s,
    }


def kfold_uncertainty(
    v_ref,
    v_turbine,
    wdir,
    alpha=None,
    dir_width: float = 10.0,
    shear_width: float = 0.05,
    n_min: int = 3,
    k: int = 10,
    method: str = "ratio",
    per_direction: bool = False,
) -> KFoldResult:
    """Category A uncertainty of the site calibration by k-fold cross validation.

    IEC 61400-12-3:2022, 10.1.1 and 10.1.2:

    1. Split the filtered records into ``k`` equal folds by time (the input order).
    2. For each fold, build the correction from the other ``k - 1`` folds (Clause 9), predict
       the turbine position wind speed in the fold, and form the residuals (Equation 3) and the
       self-consistency parameters (Equation 4).
    3. ``d_std,k``: standard deviation of the residuals in the fold (Equation 6).
       ``s_k = d_std,k * sqrt((N_k - 1) / (f * N_k))`` (Equation 7), with ``f = N_k`` minus the
       number of parameters of the trained correction: one per direction bin for ratios, one
       per direction and shear cell for ratios per shear bin, two per direction bin for
       regressions.
    4. ``s_sc = sqrt(sum(s_k²) / k)`` (Equation 5).

    Only records that get a prediction count (10.1.2: only data included in the site
    calibration); records in cells the training folds do not cover are left out of their
    fold. If a whole fold gets no prediction, its ``s`` and therefore ``s_sc`` are NaN: look at
    ``folds`` and the filtering before using the result. The symbol list of the standard gives
    the residuals in W; they are wind speeds, m/s.

    Args:
        v_ref, v_turbine, wdir, alpha, dir_width, shear_width, n_min: As in
            `correction_matrix`. Records in time order.
        k: Number of folds, 10 by default, at least 2 (10.1.1).
        method: ``"ratio"`` (`correction_matrix`) or ``"regression"``
            (`regression_by_direction`).
        per_direction: Also evaluate every direction bin on its own (with the parameters of
            that bin). Not required by the standard, useful to see which bins drive ``s_sc``.
            Equation (5) per bin averages over the folds that contain the bin.

    Returns:
        `KFoldResult`.
    """
    if k < 2:
        raise ValueError("k must be at least 2 (IEC 61400-12-3, 10.1.1)")
    if method not in ("ratio", "regression"):
        raise ValueError("method must be 'ratio' or 'regression'")
    use_alpha = alpha is not None and method == "ratio"
    df = _frame(v_ref, v_turbine, wdir, alpha, dir_width, shear_width).reset_index(drop=True)
    if len(df) < k:
        raise ValueError(f"{len(df)} records are too few for {k} folds")
    parts = np.array_split(np.arange(len(df)), k)
    rows, drows = [], []
    for i, idx in enumerate(parts, start=1):
        train = df.drop(index=idx)
        test = df.loc[idx]
        predict, params = _fit(train, use_alpha, method, dir_width, shear_width, n_min)
        pred = predict(test)
        ok = np.isfinite(pred)
        res = pred[ok] - test["v_tur"].to_numpy()[ok]
        sccp = pred[ok] / test["v_tur"].to_numpy()[ok]
        rows.append(
            {"fold": i, "start": int(idx[0]), "stop": int(idx[-1]) + 1, **_fold_stats(res, sccp, sum(params.values()))}
        )
        if per_direction:
            dbins = test["dbin"].to_numpy()[ok]
            for d in np.unique(dbins):
                sel = dbins == d
                drows.append({"fold": i, "dbin": d, **_fold_stats(res[sel], sccp[sel], params.get(d, 0))})
    folds = pd.DataFrame(rows).set_index("fold")
    s_sc = float(np.sqrt(np.sum(folds["s"].to_numpy() ** 2) / k))
    by_dir = None
    if per_direction:
        by_dir = pd.DataFrame(drows).set_index(["fold", "dbin"])
        by_dir.attrs["s_sc"] = by_dir.groupby("dbin")["s"].apply(
            lambda s: float(np.sqrt(np.sum(s.to_numpy() ** 2) / k))
        )
    return KFoldResult(s_sc, folds, by_dir)


def cumulative_self_consistency(
    factors, v_ref, v_turbine, wdir, alpha=None, dir_width: float = 10.0, records_per_hour: float = 6.0
) -> pd.DataFrame:
    """Cumulative average of the self-consistency parameter per direction bin, for the plot of 11.1.

    Args:
        factors: Correction from `correction_matrix` (built from all records).
        v_ref, v_turbine, wdir, alpha, dir_width: As in `self_consistency`. Records in time order.
        records_per_hour: 6 for 10 minute records.

    Returns:
        Long DataFrame with ``dbin``, ``n`` (records so far in the bin), ``hours`` and
        ``cum_mean``, ready to plot ``cum_mean`` over ``hours`` per bin.
    """
    pred = apply_correction(factors, v_ref, wdir, alpha, dir_width)
    meas = np.asarray(v_turbine, dtype=float)
    df = pd.DataFrame({"dbin": direction_bin(wdir, dir_width), "sccp": pred / meas}).dropna()
    df["n"] = df.groupby("dbin").cumcount() + 1
    df["cum_mean"] = df.groupby("dbin")["sccp"].cumsum() / df["n"]
    df["hours"] = df["n"] / records_per_hour
    return df[["dbin", "n", "hours", "cum_mean"]].reset_index(drop=True)


def convergence_check(
    factors,
    v_ref,
    v_turbine,
    wdir,
    alpha=None,
    dir_width: float = 10.0,
    records_per_hour: float = 6.0,
    tolerance: float = 0.005,
    min_hours: float = 16.0,
    min_share: float = 0.25,
) -> pd.DataFrame:
    """Convergence check of the self-consistency parameter per direction bin, IEC 61400-12-3:2022 11.1.

    The cumulative average shall converge to within 0.5 % of the final average within the
    larger of 16 h of data or 25 % of the records in the bin. Checked here as: from that point
    on, every cumulative average stays within ``tolerance`` (relative) of the final one.

    A bin that fails needs explanation or further filtering; if that does not help, the
    self-consistency check of Annex A during the power curve test decides, and if that fails
    too, the bin leaves the measurement sector. There is no uncertainty penalty for this check,
    the k-fold uncertainty is expected to cover it (11.1).

    Args:
        factors, v_ref, v_turbine, wdir, alpha, dir_width, records_per_hour: As in
            `cumulative_self_consistency`.
        tolerance: 0.005 (0.5 %).
        min_hours, min_share: 16 h and 25 %.

    Returns:
        DataFrame per direction bin with ``n``, ``hours``, ``n_from`` (record from which the
        criterion applies), ``final``, ``max_deviation`` (relative, from ``n_from`` on) and
        ``converged``.
    """
    cum = cumulative_self_consistency(factors, v_ref, v_turbine, wdir, alpha, dir_width, records_per_hour)
    rows = []
    for d, g in cum.groupby("dbin"):
        n = len(g)
        n_from = int(max(np.ceil(min_hours * records_per_hour), np.ceil(min_share * n)))
        final = float(g["cum_mean"].iloc[-1])
        tail = g["cum_mean"].to_numpy()[n_from - 1 :] if n >= n_from else np.array([])
        dev = float(np.max(np.abs(tail / final - 1.0))) if tail.size else np.nan
        rows.append(
            {
                "dbin": d,
                "n": n,
                "hours": n / records_per_hour,
                "n_from": n_from,
                "final": final,
                "max_deviation": dev,
                "converged": bool(tail.size) and dev <= tolerance,
            }
        )
    return pd.DataFrame(rows).set_index("dbin")
