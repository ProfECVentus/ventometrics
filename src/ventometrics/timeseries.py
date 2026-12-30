"""Time series tools: resampling with direction statistics and minimum coverage, availability,
mean of monthly means, profiles, gaps, time shifts and merging of data sets.

All functions need a pandas Series or DataFrame with a DatetimeIndex.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ._utils import infer_freq, period_mask, require_datetime_index
from .direction import _YAMARTINO_C, components_to_direction, wind_components
from .sensors import combine_by_direction  # noqa: F401  (kept here for backward compatibility)

__all__ = [
    "resample",
    "availability",
    "momm",
    "diurnal_profile",
    "month_hour_table",
    "regularise",
    "find_gaps",
    "flag_periods",
    "align",
    "offset_timestamps",
    "merge_by_period",
]

_SIMPLE_STATS = ("mean", "max", "min", "std", "median", "sum", "count")
_ALL_STATS = _SIMPLE_STATS + ("mean_dir", "std_dir")
_DAYS_PER_MONTH = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def _resample_kwargs(label, closed) -> dict:
    kwargs = {}
    if label is not None:
        kwargs["label"] = label
    if closed is not None:
        kwargs["closed"] = closed
    return kwargs


def _step(data, freq) -> pd.Timedelta:
    return pd.Timedelta(freq) if freq is not None else infer_freq(data.index)


def _expected_counts(data, period: str, step: pd.Timedelta, kwargs: dict) -> pd.Series:
    """Number of samples a complete period holds, for every period touched by ``data``.

    A regular grid with the sampling interval is laid two periods beyond both ends of the
    data, so the first and the last period are counted in full (a month with data on 10 of
    31 days has a coverage of about 0.32, not 1).
    """
    offset = pd.tseries.frequencies.to_offset(period)
    first, last = data.index.min(), data.index.max()
    n_before = int(np.ceil((first - (first - 2 * offset)) / step))
    n_after = int(np.ceil(((last + 2 * offset) - last) / step))
    grid = pd.date_range(first - n_before * step, last + n_after * step, freq=step)
    return pd.Series(1.0, index=grid).resample(period, **kwargs).count()


def _coverage(data, period: str, step: pd.Timedelta, kwargs: dict):
    valid = data.resample(period, **kwargs).count()
    expected = _expected_counts(data, period, step, kwargs).reindex(valid.index)
    if isinstance(valid, pd.DataFrame):
        return valid.div(expected, axis=0)
    return valid / expected


def _resample_one(data, stat: str, period: str, kwargs: dict):
    if stat in _SIMPLE_STATS:
        return getattr(data.resample(period, **kwargs), stat)()
    if stat == "mean_dir":
        u, v = wind_components(data.astype(float))
        return components_to_direction(u.resample(period, **kwargs).mean(), v.resample(period, **kwargs).mean())
    if stat == "std_dir":
        rad = np.radians(data.astype(float))
        n = data.astype(float).resample(period, **kwargs).count()
        s = np.sin(rad).resample(period, **kwargs).sum() / n
        c = np.cos(rad).resample(period, **kwargs).sum() / n
        eps = np.sqrt((1.0 - (s**2 + c**2)).clip(lower=0.0))
        return np.degrees(np.arcsin(eps) * (1.0 + _YAMARTINO_C * eps**3))
    raise ValueError(f"unknown stat {stat!r}, use one of {_ALL_STATS}")


def resample(
    data,
    stat="mean",
    period: str = "1ME",
    label: str | None = "right",
    closed: str | None = None,
    min_coverage: float | None = None,
    freq=None,
):
    """Resample to a coarser period and compute a statistic.

    Args:
        data: Series or DataFrame with a DatetimeIndex.
        stat: ``"mean"``, ``"max"``, ``"min"``, ``"std"``, ``"median"``, ``"sum"``, ``"count"``,
            or for wind direction ``"mean_dir"`` (vector mean) and ``"std_dir"`` (Yamartino).
            For a DataFrame also a dict ``{column: stat}`` with an entry for every column,
            for example ``{"ws_100": "mean", "wd_96": "mean_dir"}``.
        period: pandas offset alias, for example ``"10min"``, ``"1h"``, ``"1D"``, ``"1ME"``
            (month end) or ``"1YE"`` (year end).
        label: Which bin edge labels the result (``"right"`` or ``"left"``).
        closed: Which bin edge is included. Default is the pandas default for the period.
        min_coverage: Minimum fraction of valid samples (0 to 1) a period needs. Periods with
            less give NaN. The fraction is counted against the complete period, so a month
            that is only partly measured counts as partly covered. None keeps every period.
        freq: Sampling interval of ``data`` for the coverage, for example ``"10min"``.
            Default is the most common step in the index.

    Returns:
        Same type as ``data`` with one row per period.
    """
    require_datetime_index(data)
    kwargs = _resample_kwargs(label, closed)

    if isinstance(stat, Mapping):
        if not isinstance(data, pd.DataFrame):
            raise TypeError("a dict of statistics needs a DataFrame")
        missing = [c for c in data.columns if c not in stat]
        if missing:
            raise ValueError(f"no statistic given for the columns {missing}")
        result = pd.concat({col: _resample_one(data[col], stat[col], period, kwargs) for col in data.columns}, axis=1)
    else:
        result = _resample_one(data, stat, period, kwargs)

    if min_coverage is not None:
        if not 0.0 <= min_coverage <= 1.0:
            raise ValueError("min_coverage must be between 0 and 1")
        cov = _coverage(data, period, _step(data, freq), kwargs)
        result = result.where(cov >= min_coverage)
    return result


def availability(data, period: str = "1ME", freq=None, label: str | None = "right", closed: str | None = None):
    """Fraction of valid (non NaN) samples per period, between 0 and 1.

    The expected number of samples is that of the complete period at the sampling
    interval ``freq`` (default: the most common step in the index). The first and the last
    period therefore show how much of the whole period is measured.
    """
    require_datetime_index(data)
    return _coverage(data, period, _step(data, freq), _resample_kwargs(label, closed))


def momm(data, min_coverage: float | None = None, freq=None, weight_by_days: bool = True):
    """Mean of monthly means.

    Monthly means are averaged per calendar month (all Januaries, all Februaries, ...), then
    the 12 calendar month means are averaged, by default weighted with the days per month
    (February 28.25). This removes the seasonal bias of a measurement that does not cover
    whole years.

    Args:
        data: Series or DataFrame with a DatetimeIndex.
        min_coverage: Monthly means with less coverage are dropped (see `resample`).
        freq: Sampling interval for the coverage.
        weight_by_days: Weight the calendar months with their number of days.

    Returns:
        A float for a Series, a Series per column for a DataFrame. NaN if a calendar month
        has no valid monthly mean.
    """
    monthly = resample(data, "mean", "1ME", min_coverage=min_coverage, freq=freq)
    by_month = monthly.groupby(monthly.index.month).mean().reindex(range(1, 13))
    weights = _DAYS_PER_MONTH if weight_by_days else np.ones(12)

    def weighted(values: np.ndarray) -> float:
        if np.isnan(values).any():
            return np.nan
        return float(np.sum(values * weights) / np.sum(weights))

    if isinstance(by_month, pd.DataFrame):
        return pd.Series({col: weighted(by_month[col].to_numpy(dtype=float)) for col in by_month.columns}, name="momm")
    return weighted(by_month.to_numpy(dtype=float))


def diurnal_profile(data, stat: str = "mean"):
    """Statistic per hour of the day (index 0 to 23). Not suitable for wind direction."""
    require_datetime_index(data)
    return data.groupby(data.index.hour).agg(stat).rename_axis("hour")


def month_hour_table(series: pd.Series, stat: str = "mean") -> pd.DataFrame:
    """12 x 24 table of a statistic per calendar month (rows) and hour of day (columns)."""
    require_datetime_index(series)
    table = series.groupby([series.index.month, series.index.hour]).agg(stat).unstack()
    return table.rename_axis(index="month", columns="hour")


def regularise(data, freq=None):
    """Reindex onto a complete regular time grid. Missing timestamps become NaN rows."""
    require_datetime_index(data)
    step = _step(data, freq)
    grid = pd.date_range(data.index.min(), data.index.max(), freq=step)
    return data[~data.index.duplicated(keep="first")].reindex(grid)


def find_gaps(data, freq=None, min_length: int = 1) -> pd.DataFrame:
    """List gaps (missing timestamps or NaN). For a DataFrame a row counts as missing if all values are NaN.

    Returns:
        DataFrame with the columns ``start``, ``end`` (first and last missing timestamp),
        ``n_missing`` and ``duration``.
    """
    step = _step(data, freq)
    reg = regularise(data, step)
    missing = reg.isna().all(axis=1) if isinstance(reg, pd.DataFrame) else reg.isna()
    run_id = (missing != missing.shift()).cumsum()
    runs = missing[missing].groupby(run_id[missing])
    rows = [
        {"start": g.index[0], "end": g.index[-1], "n_missing": len(g), "duration": len(g) * step}
        for _, g in runs
        if len(g) >= min_length
    ]
    return pd.DataFrame(rows, columns=["start", "end", "n_missing", "duration"])


def flag_periods(flag: pd.Series, max_gap="10min") -> pd.DataFrame:
    """List the periods in which a flag is set, for the documentation of a data filter.

    Args:
        flag: Boolean Series with a DatetimeIndex in time order.
        max_gap: Marked records further apart than this start a new period.

    Returns:
        DataFrame with the columns ``start``, ``end`` (first and last marked timestamp) and
        ``records``.

    Example:
        >>> idx = pd.date_range("2025-01-01", periods=6, freq="10min")
        >>> flag_periods(pd.Series([True, True, False, False, True, False], index=idx))["records"].tolist()
        [2, 1]
    """
    require_datetime_index(flag)
    t = flag.index[flag.astype("boolean").fillna(False).to_numpy(dtype=bool)].to_series()
    block = (t.diff() > pd.Timedelta(max_gap)).cumsum()
    rows = [{"start": g.iloc[0], "end": g.iloc[-1], "records": len(g)} for _, g in t.groupby(block)]
    return pd.DataFrame(rows, columns=["start", "end", "records"])


def align(*objs):
    """Restrict several Series or DataFrames to their common timestamps."""
    if len(objs) < 2:
        raise ValueError("need at least two objects")
    common = objs[0].index
    for obj in objs[1:]:
        common = common.intersection(obj.index)
    return tuple(obj.loc[common] for obj in objs)


def offset_timestamps(data, offset, periods=None):
    """Shift timestamps, for example to correct a logger clock or a time zone setting.

    Args:
        data: Series or DataFrame with a DatetimeIndex.
        offset: Shift as a pandas Timedelta or string, for example ``"1h"`` or ``"-10min"``.
        periods: Only shift timestamps in these periods: one ``(start, end)`` pair or a list
            of pairs, ``start`` included, ``end`` not. Default: all timestamps.

    Returns:
        A copy with the new index, sorted by time.

    Raises:
        ValueError: If the shift makes timestamps collide.
    """
    require_datetime_index(data)
    shift = pd.Timedelta(offset)
    mask = period_mask(data.index, periods)
    out = data.copy()
    out.index = data.index.where(~mask, data.index + shift)
    if out.index.has_duplicates:
        raise ValueError("the shift makes timestamps collide, check offset and periods")
    return out.sort_index()


def merge_by_period(
    data_1,
    data_2,
    period: str = "1h",
    stat_1="mean",
    stat_2="mean",
    min_coverage_1: float | None = None,
    min_coverage_2: float | None = None,
    label: str | None = "right",
    closed: str | None = None,
) -> pd.DataFrame:
    """Bring two data sets with different time resolution onto a common period.

    Each data set is resampled with `resample` (own statistics and own minimum
    coverage), then both are joined on the periods they have in common. Typical use: a
    10 minute mast and hourly reanalysis data, or two loggers.

    Args:
        data_1, data_2: Series (with a name) or DataFrames with a DatetimeIndex.
        period: Common period, for example ``"1h"``.
        stat_1, stat_2: Statistic or dict ``{column: stat}`` per data set.
        min_coverage_1, min_coverage_2: Minimum coverage per data set.
        label, closed: As in `resample`, used for both.

    Returns:
        DataFrame with the columns of both data sets on the common periods.
    """
    frames = []
    for data, stat, cov in ((data_1, stat_1, min_coverage_1), (data_2, stat_2, min_coverage_2)):
        res = resample(data, stat, period, label=label, closed=closed, min_coverage=cov)
        if isinstance(res, pd.Series):
            if res.name is None:
                raise ValueError("a Series needs a name to be merged")
            res = res.to_frame()
        frames.append(res)
    overlap = frames[0].columns.intersection(frames[1].columns)
    if len(overlap):
        raise ValueError(f"both data sets have the columns {list(overlap)}, rename them first")
    return pd.concat(frames, axis=1, join="inner")
