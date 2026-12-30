"""Logger clock errors: find them, correct them and prove the correction.

Loggers that synchronise their clock with a time server can jump by a whole hour, for example
when the time zone or the daylight saving setting of the server is wrong. All records until the
next synchronisation then carry a wrong timestamp, and joining them with a second logger (the
wind turbine in a power performance test) pairs wind speed and power of different hours.

Three steps:

1. `shift_from_difference` turns the clock difference stored by the logger into a time shift
   per record.
2. `shift_clock` applies it and handles the timestamps that then occur twice.
3. `shift_correlation` checks the result against an independent logger.

`shift_correlation` also works without a stored difference: it finds the offset between two
loggers from the data alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._utils import require_datetime_index

__all__ = ["shift_from_difference", "shift_clock", "shift_correlation"]


def shift_from_difference(
    difference: pd.Series, step="1h", tolerance="10min", unit: str = "ms", sign: str = "negative"
) -> pd.Series:
    """Time shift per record from the clock difference that the logger stored.

    Many loggers store the size of the **last clock adjustment**, not the present error. After
    a wrong synchronisation by -1 h the records are one hour late in the past and need +1 h.
    After the next, correct synchronisation the logger reports +1 h, but these records are
    right. So by default only negative differences are corrected. Confirm the choice with
    `shift_correlation`, separately for the records with negative and with positive difference.

    Args:
        difference: Clock difference per record. NaN counts as no difference.
        step: Size of the jumps. Only whole multiples of it are corrected.
        tolerance: Largest distance of the difference from a whole multiple of ``step``.
            Differences outside are left alone, a clock drift is not a jump.
        unit: Unit of ``difference`` (pandas unit, for example ``"ms"`` or ``"s"``).
        sign: ``"negative"``, ``"positive"`` or ``"both"``: which differences to correct.

    Returns:
        Series of Timedelta: the time to add to the timestamp, zero where nothing is wrong.

    Example:
        >>> d = pd.Series([12.0, -3.6e6, -3.6e6, 3.6e6, float("nan")])
        >>> (shift_from_difference(d) / pd.Timedelta("1h")).tolist()
        [0.0, 1.0, 1.0, 0.0, 0.0]
    """
    if sign not in ("negative", "positive", "both"):
        raise ValueError("sign must be 'negative', 'positive' or 'both'")
    one, tol = pd.Timedelta(step), pd.Timedelta(tolerance)
    if one <= pd.Timedelta(0) or not pd.Timedelta(0) <= tol < one / 2:
        raise ValueError("step must be positive and tolerance between 0 and half a step")
    diff_s = difference.astype(float).fillna(0.0) * pd.Timedelta(1, unit=unit).total_seconds()
    multiple = np.round(diff_s / one.total_seconds())
    near = (diff_s - multiple * one.total_seconds()).abs() <= tol.total_seconds()
    use = near & (multiple != 0)
    if sign == "negative":
        use &= multiple < 0
    elif sign == "positive":
        use &= multiple > 0
    return (-multiple.where(use, 0.0) * one.total_seconds()).pipe(pd.to_timedelta, unit="s")


def shift_clock(data, shift, collisions: str = "drop"):
    """Add a time shift per record to the timestamps and sort the result.

    Args:
        data: Series or DataFrame with a DatetimeIndex. Timestamps may occur twice, which is
            normal for a clock that jumped back.
        shift: Timedelta per record in the order of ``data`` (from `shift_from_difference`), or
            one Timedelta for all records.
        collisions: What to do if two records have the same timestamp after the shift:
            ``"drop"`` removes all of them, because it is unknown which one is right,
            ``"first"`` keeps the first one, ``"raise"`` stops.

    Returns:
        A copy with corrected timestamps, sorted by time.

    Example:
        >>> idx = pd.DatetimeIndex(["2025-01-01 01:00", "2025-01-01 00:10", "2025-01-01 00:20"])
        >>> s = pd.Series([1.0, 2.0, 3.0], index=idx)
        >>> shift_clock(s, pd.to_timedelta([0, 1, 1], unit="h")).index.strftime("%H:%M").tolist()
        ['01:00', '01:10', '01:20']
    """
    require_datetime_index(data)
    if collisions not in ("drop", "first", "raise"):
        raise ValueError("collisions must be 'drop', 'first' or 'raise'")
    if np.ndim(shift) and len(shift) != len(data):
        raise ValueError("shift needs one value per record")
    delta = pd.TimedeltaIndex(shift) if np.ndim(shift) else pd.Timedelta(shift)
    out = data.copy()
    out.index = data.index + delta
    out.index.name = data.index.name
    if out.index.duplicated().any():
        if collisions == "raise":
            raise ValueError("timestamps collide after the shift")
        out = out[~out.index.duplicated(keep="first" if collisions == "first" else False)]
    return out.sort_index()


def shift_correlation(series: pd.Series, reference: pd.Series, shifts=("-1h", "0h", "1h"), freq="10min") -> pd.Series:
    """Correlation of the record to record changes of two loggers for trial time shifts.

    Changes react much more sharply to a time error than the values themselves, because wind
    speed and power stay similar over an hour, but their short term changes do not. The highest
    correlation marks the shift that ``series`` needs to match ``reference``. For a correct
    clock this is zero.

    Args:
        series: Signal of the logger to check, for example the hub height wind speed.
        reference: Signal of an independent logger, for example the turbine power.
        shifts: Trial shifts added to the timestamps of ``series``.
        freq: Record length. Only changes between direct neighbours count.

    Returns:
        Series of correlation coefficients, indexed by the shifts as Timedelta.
    """
    require_datetime_index(series)
    require_datetime_index(reference)
    # duplicated() instead of has_duplicates: pandas 2.2 passes the cached answer on to slices
    if series.index.duplicated().any() or reference.index.duplicated().any():
        raise ValueError("timestamps must be unique, check parts with different clock errors separately")
    s, step = series.sort_index(), pd.Timedelta(freq)
    direct = (s.index.to_series().diff() == step).to_numpy()
    out = {}
    for shift in shifts:
        delta = pd.Timedelta(shift)
        moved = pd.Series(s.to_numpy(dtype=float), index=s.index + delta)
        ref = reference.reindex(moved.index).astype(float)
        out[delta] = moved.diff()[direct].corr(ref.diff()[direct])
    return pd.Series(out, name="correlation")
