"""Cup anemometer uncertainty and the in-situ comparison.

IEC 61400-50-1:2022 (clauses 9 and 11.3). The same calibration and classification
uncertainties are used in IEC 61400-12-1 Ed. 1 (2005, Annexes F, I) and Ed. 2 (2017,
Annexes E, F, I).

Uncertainty functions:

- `class_uncertainty`: Operational (classification) uncertainty of a class ``k`` cup.
- `certificate_uncertainty`: Standard uncertainty per point of a wind tunnel certificate.
- `calibration_drift`: Largest difference between pre and post calibration.

In-situ comparison of a primary and a control anemometer (clause 9 of IEC 61400-50-1):

1. Transfer function from period 1: `insitu_regression` (binning option 1, Eq. 23) or
   `insitu_bin_table` (binning option 2, Eq. 24).
2. Estimate for period 2: `insitu_predict_bins` (option 2), or ``m * v + b`` (option 1).
3. `insitu_evaluate` (gamma, sigma, delta per bin, Eq. 25 to 27) and `insitu_verdict`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "class_uncertainty",
    "certificate_uncertainty",
    "interpolate_uncertainty",
    "calibration_drift",
    "postcal_verdict",
    "insitu_regression",
    "insitu_bin_table",
    "insitu_predict_bins",
    "insitu_evaluate",
    "insitu_verdict",
]


def class_uncertainty(k: float, v):
    """Operational uncertainty of a cup anemometer of class ``k``: ``(0.05 + 0.005 v) * k / sqrt(3)`` m/s.

    Example:
        >>> round(float(class_uncertainty(2.7, 4.0)), 4)
        0.1091
    """
    return (0.05 + 0.005 * np.asarray(v, dtype=float)) * k / np.sqrt(3.0)


def certificate_uncertainty(v_ref, u_ref, u_dut, slope: float, coverage_factor: float = 2.0) -> pd.DataFrame:
    """Standard calibration uncertainty per measuring point of a wind tunnel certificate.

    The certificate gives expanded uncertainties of the reference speed ``u_ref`` (m/s) and of
    the anemometer output ``u_dut`` (Hz). The output part is converted to m/s with the slope:
    ``u_cal = sqrt((u_ref / k)^2 + (slope * u_dut / k)^2)``.

    Returns:
        DataFrame sorted by ``v_ref`` with ``u_ref_std``, ``u_dut_std`` and ``u_cal`` in m/s.
    """
    out = pd.DataFrame(
        {
            "v_ref": np.asarray(v_ref, dtype=float),
            "u_ref": np.asarray(u_ref, dtype=float),
            "u_dut": np.asarray(u_dut, dtype=float),
        }
    ).sort_values("v_ref")
    out["u_ref_std"] = out["u_ref"] / coverage_factor
    out["u_dut_std"] = slope * out["u_dut"] / coverage_factor
    out["u_cal"] = np.hypot(out["u_ref_std"], out["u_dut_std"])
    return out.reset_index(drop=True)


def interpolate_uncertainty(v_points, u_points, v):
    """Uncertainty at wind speed(s) ``v``, linear between the points, constant outside."""
    order = np.argsort(np.asarray(v_points, dtype=float))
    return np.interp(v, np.asarray(v_points, dtype=float)[order], np.asarray(u_points, dtype=float)[order])


def _largest_difference(pre, post, v_range) -> tuple[float, float]:
    v = np.linspace(v_range[0], v_range[1], 8001)
    f = (v - pre[1]) / pre[0]
    diff = np.abs(post[0] * f + post[1] - v)
    i = int(np.argmax(diff))
    return float(diff[i]), float(v[i])


def calibration_drift(
    pre: tuple[float, float], post: tuple[float, float], v_range=(4.0, 12.0), cap: float | None = 0.2
):
    """Uncertainty component u_VS,postcal from pre and post calibration (IEC 61400-50-1:2022, 11.3.3).

    The component is the largest difference between pre and post calibration in the range
    4 m/s to 12 m/s, up to a maximum of 0.2 m/s. ``pre`` and ``post`` are ``(slope, offset)`` of
    ``v = slope * f + offset``. The difference ``v_post(f) - v_pre(f)`` is evaluated at the same
    raw signal ``f`` for all ``v_pre`` in ``v_range``.

    A difference above 0.2 m/s is cut to 0.2 m/s here, as the standard says. Such a large drift
    still points to a damaged or worn sensor: check it with `postcal_verdict`, which reports the
    uncut value, and decide on the data after the laboratory procedure.

    Args:
        pre, post: ``(slope, offset)`` of the pre and post calibration.
        v_range: Wind speed range of the comparison in m/s.
        cap: Upper limit in m/s, 0.2 after the standard. ``None`` returns the uncut difference.

    Returns:
        ``(difference in m/s, wind speed where the largest difference occurs)``.

    Example:
        >>> d, v = calibration_drift((0.04609, 0.276), (0.04619, 0.257))
        >>> round(d, 4), round(v, 1)
        (0.0109, 4.0)
    """
    diff, at = _largest_difference(pre, post, v_range)
    return (diff if cap is None else min(diff, cap)), at


def postcal_verdict(
    pre: tuple[float, float], post: tuple[float, float], v_range=(4.0, 12.0), limit: float = 0.2
) -> dict:
    """Check of the post calibration against the 0.2 m/s limit of IEC 61400-50-1:2022, 11.3.3.

    `calibration_drift` cuts a larger difference to 0.2 m/s without notice. This function makes
    it visible, so that a drifted sensor is not hidden behind a capped uncertainty.

    Returns:
        ``{"result", "drift", "at_speed", "u_postcal"}``. ``result`` is ``"PASSED"`` if the uncut
        difference is at most ``limit``, otherwise ``"EXCEEDS LIMIT"``. ``drift`` is the uncut
        difference, ``u_postcal`` the uncertainty component (capped at ``limit``).

    Example:
        >>> postcal_verdict((0.04612, 0.238), (0.04591, 0.208))["result"]
        'PASSED'
        >>> v = postcal_verdict((0.0461, 0.24), (0.0475, 0.20))
        >>> v["result"], round(v["drift"], 3), v["u_postcal"]
        ('EXCEEDS LIMIT', 0.317, 0.2)
    """
    diff, at = _largest_difference(pre, post, v_range)
    return {
        "result": "PASSED" if diff <= limit else "EXCEEDS LIMIT",
        "drift": diff,
        "at_speed": at,
        "u_postcal": min(diff, limit),
    }


def _bin_lower_edge(v, width: float, offset: float):
    return np.floor((np.asarray(v, dtype=float) - offset) / width) * width + offset


def insitu_regression(
    v_control, v_primary, basis: str = "all", bin_width: float = 1.0, bin_offset: float = 0.0, n_min: int = 3
):
    """Binning option 1 (Eq. 23): least squares line ``v_primary = m * v_control + b`` from period 1.

    Args:
        v_control, v_primary: Valid records of period 1 (in sector and speed range).
        basis: ``"all"`` records or ``"bins"`` (bin averages with at least ``n_min`` records).

    Returns:
        ``(m, b, n)`` with the number of points used.
    """
    x = np.asarray(v_control, dtype=float)
    y = np.asarray(v_primary, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if basis == "bins":
        df = pd.DataFrame({"x": x, "y": y, "b": _bin_lower_edge(x, bin_width, bin_offset)})
        g = df.groupby("b")
        keep = g.size() >= n_min
        x, y = g["x"].mean()[keep].to_numpy(), g["y"].mean()[keep].to_numpy()
    elif basis != "all":
        raise ValueError("basis must be 'all' or 'bins'")
    if x.size < 2:
        raise ValueError("not enough data for the regression")
    m, b = np.polyfit(x, y, 1)
    return float(m), float(b), int(x.size)


def _direction_bin(wdir, sector_start: float, width: float):
    return np.floor(((np.asarray(wdir, dtype=float) - sector_start) % 360.0) / width).astype(int)


def insitu_bin_table(
    v_control,
    v_primary,
    wdir,
    sector_start: float,
    dir_width: float = 10.0,
    speed_edges=(0, 4, 8, 12, 16),
    n_min: int = 3,
):
    """Binning option 2: bin averages per direction bin (from the sector start) and speed bin of period 1.

    Returns:
        DataFrame indexed by (direction bin, speed bin) with ``vc``, ``vp`` and ``n``; only bins
        with at least ``n_min`` records.
    """
    edges = np.asarray(speed_edges, dtype=float)
    df = pd.DataFrame(
        {
            "vc": np.asarray(v_control, dtype=float),
            "vp": np.asarray(v_primary, dtype=float),
            "wd": np.asarray(wdir, dtype=float),
        }
    ).dropna()
    df["dbin"] = _direction_bin(df["wd"], sector_start, dir_width)
    df["sbin"] = pd.cut(df["vc"], edges, right=False, labels=False)
    df = df.dropna(subset=["sbin"])
    df["sbin"] = df["sbin"].astype(int)
    tab = df.groupby(["dbin", "sbin"]).agg(vc=("vc", "mean"), vp=("vp", "mean"), n=("vc", "size"))
    return tab[tab["n"] >= n_min]


def insitu_predict_bins(
    table: pd.DataFrame, v_control, wdir, sector_start: float, dir_width: float = 10.0, speed_edges=(0, 4, 8, 12, 16)
):
    """Binning option 2 (Eq. 24): estimate of the primary speed for period 2.

    Piecewise linear interpolation in the bin averages of the direction bin, linear
    extrapolation from the outer segments up to the borders of the covered speed bins,
    the ratio of the averages if only one speed bin is covered. Outside: NaN.
    """
    edges = np.asarray(speed_edges, dtype=float)
    vc = np.asarray(v_control, dtype=float)
    dbin = _direction_bin(wdir, sector_start, dir_width)
    est = np.full(vc.shape, np.nan)
    covered = table.index.get_level_values(0)
    for d in np.unique(dbin):
        if d not in covered:
            continue
        t = table.loc[d].sort_values("vc")
        lo, hi = edges[t.index.min()], edges[t.index.max() + 1]
        sel = (dbin == d) & (vc >= lo) & (vc < hi)
        x = vc[sel]
        xs, ys = t["vc"].to_numpy(), t["vp"].to_numpy()
        if len(t) == 1:
            est[sel] = x * ys[0] / xs[0]
            continue
        y = np.interp(x, xs, ys)
        left, right = x < xs[0], x > xs[-1]
        y[left] = ys[0] + (ys[1] - ys[0]) / (xs[1] - xs[0]) * (x[left] - xs[0])
        y[right] = ys[-1] + (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) * (x[right] - xs[-1])
        est[sel] = y
    return est


def insitu_evaluate(
    v_control,
    v_primary,
    v_estimated,
    bin_width: float = 1.0,
    bin_offset: float = 0.0,
    n_min: int = 3,
    delta_pass: float = 0.1,
) -> pd.DataFrame:
    """Evaluation of period 2 per bin of the control anemometer.

    ``gamma = mean(V_est - V_meas)`` (Eq. 25), ``sigma = std(V_est - V_meas; n-1) / sqrt(n)``
    (Eq. 26 in the corrected form), ``delta = sqrt(gamma^2 + sigma^2)`` (Eq. 27).

    Returns:
        DataFrame indexed by the lower bin edge with ``v_control``, ``n``, ``gamma``, ``sigma``,
        ``delta``, ``enough_data`` and ``passed``.
    """
    df = pd.DataFrame(
        {
            "vc": np.asarray(v_control, dtype=float),
            "diff": np.asarray(v_estimated, dtype=float) - np.asarray(v_primary, dtype=float),
        }
    ).dropna()
    df["bin"] = _bin_lower_edge(df["vc"], bin_width, bin_offset)
    g = df.groupby("bin")
    out = pd.DataFrame(
        {"v_control": g["vc"].mean(), "n": g.size(), "gamma": g["diff"].mean(), "stdev": g["diff"].std()}
    )
    out["sigma"] = out["stdev"] / np.sqrt(out["n"])
    out["delta"] = np.hypot(out["gamma"], out["sigma"])
    out["enough_data"] = out["n"] >= n_min
    out["passed"] = out["delta"] < delta_pass
    return out.drop(columns="stdev").rename_axis("bin_lower")


def insitu_verdict(delta, delta_pass: float = 0.1, delta_reject: float = 0.2) -> dict:
    """Overall result of the in-situ comparison (clause 9.4 of IEC 61400-50-1).

    - All ``delta < delta_pass``: ``"PASSED"``, no additional uncertainty.
    - Largest ``delta`` up to ``delta_reject``: ``"PASSED WITH PENALTY"``, the calibration
      uncertainty is raised to at least the largest ``delta``.
    - Any ``delta > delta_reject``: ``"FAILED"``.
    """
    d = np.asarray(delta, dtype=float)
    d_max = float(np.nanmax(d))
    if np.any(d > delta_reject):
        return {"result": "FAILED", "delta_max": d_max, "u_postcal": np.nan}
    if np.any(d >= delta_pass):
        return {"result": "PASSED WITH PENALTY", "delta_max": d_max, "u_postcal": d_max}
    return {"result": "PASSED", "delta_max": d_max, "u_postcal": 0.0}
