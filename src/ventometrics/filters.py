"""Serial data filtering with a record count per step (IEC 61400-12-1 clause 8 and 9.2), and
rules that mark faulty records: icing, constant values, spikes.

Filters are applied one after the other. Each step counts only the records rejected among
those left by the previous steps, so no record is counted twice, as the standard and the
MEASNET round robins require.

Example::

    steps = [
        ("outside sector", lambda d: vm.in_sector(d["wd"], 250, 290)),
        ("turbine status", lambda d: d["status"] == 1),
        ("quality", lambda d: (d["ws_min"] > 0) & d["counter"].between(599, 600)),
    ]
    valid, report = vm.filters.serial_filter(df, steps)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["serial_filter", "within", "icing", "constant_values", "spikes"]


def within(values, low: float, high: float, closed: str = "both"):
    """True where ``low <= values <= high`` (``closed="both"``) or ``low <= values < high`` (``"left"``).

    NaN gives False.
    """
    v = np.asarray(values, dtype=float) if not isinstance(values, pd.Series) else values.astype(float)
    if closed == "both":
        return (v >= low) & (v <= high)
    if closed == "left":
        return (v >= low) & (v < high)
    raise ValueError("closed must be 'both' or 'left'")


def serial_filter(data: pd.DataFrame, steps) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply filters one after the other.

    Args:
        data: Records to filter.
        steps: List of ``(name, keep)``. ``keep`` is a function of the remaining DataFrame that
            returns True for the records to keep, or a boolean Series on the original index.

    Returns:
        ``(kept records, report)``. The report has one row per step with ``rejected`` and
        ``remaining``, and a first row ``initial``.
    """
    current = data
    rows = [{"step": "initial", "rejected": 0, "remaining": len(data)}]
    for name, keep in steps:
        mask = keep(current) if callable(keep) else keep.reindex(current.index)
        mask = pd.Series(mask, index=current.index).astype("boolean").fillna(False).astype(bool)
        rejected = int((~mask).sum())
        current = current[mask]
        rows.append({"step": name, "rejected": rejected, "remaining": len(current)})
    return current, pd.DataFrame(rows).set_index("step")


def _same_run(index, max_gap) -> np.ndarray:
    """Number of the uninterrupted block that each record belongs to."""
    if max_gap is None:
        return np.zeros(len(index), dtype=int)
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("max_gap needs a DatetimeIndex")
    return (index.to_series().diff() > pd.Timedelta(max_gap)).cumsum().to_numpy()


def icing(
    data: pd.DataFrame,
    temperature: str,
    anemometers,
    humidity: str | None = None,
    pairs=(),
    shear_pair: tuple[str, str] | None = None,
    t_max: float = 2.0,
    rh_min: float = 95.0,
    std_max: float = 0.01,
    mean_max: float = 0.5,
    pair_deviation: float = 0.05,
    shear_ratio: float = 0.85,
    margin: int = 3,
    max_gap=None,
) -> pd.Series:
    """Icing of cup anemometers from standstill, deviation of a pair and inverted shear.

    An event starts where it is cold and humid and a cup anemometer stands still (standard
    deviation below ``std_max`` and mean below ``mean_max``). It is extended over all
    neighbouring records that are cold, humid and suspicious: standstill, two anemometers at the
    same height deviate, or the upper anemometer is much slower than the lower one. Finally
    ``margin`` records are added at both ends. Cold and humid records without any standstill
    are not marked.

    This rule is a convention, not part of a standard. Check it against the time series of the
    site before relying on it, in particular for heated anemometers.

    Args:
        data: Records in time order.
        temperature: Column with the air temperature in degC.
        anemometers: List of ``(mean column, standard deviation column)`` in m/s.
        humidity: Column with the relative humidity in %. Without it only the temperature counts.
        pairs: List of ``(mean column, mean column)`` of anemometers at the same height.
        shear_pair: ``(upper mean column, lower mean column)``.
        t_max: Highest temperature with icing in degC (below).
        rh_min: Lowest relative humidity with icing in % (at or above).
        std_max: Standard deviation of a standstill in m/s (below).
        mean_max: Mean of a standstill in m/s (below).
        pair_deviation: Relative deviation of a pair (above).
        shear_ratio: Ratio upper to lower wind speed (below).
        margin: Number of records added before and after an event.
        max_gap: Longest time between two records that still count as neighbours, for example
            ``"10min"``. Default: records next to each other in ``data`` are neighbours.

    Returns:
        Boolean Series, True for records with icing.
    """
    cold = data[temperature] < t_max
    if humidity is not None:
        cold &= data[humidity] >= rh_min
    still = pd.Series(False, index=data.index)
    for mean_col, std_col in anemometers:
        still |= (data[std_col] < std_max) & (data[mean_col] < mean_max)
    odd = still.copy()
    for a, b in pairs:
        odd |= (data[a] / data[b] - 1).abs() > pair_deviation
    if shear_pair is not None:
        odd |= data[shear_pair[0]] / data[shear_pair[1]] < shear_ratio
    seed, suspect = (cold & still).to_numpy(), (cold & odd).to_numpy()
    block = _same_run(data.index, max_gap)
    new_run = np.ones(len(data), dtype=bool)
    new_run[1:] = (suspect[1:] != suspect[:-1]) | (block[1:] != block[:-1])
    run = np.cumsum(new_run)
    flag = suspect & np.isin(run, run[seed])
    out = flag.copy()
    for k in range(1, min(margin, len(data) - 1) + 1):
        near = block[k:] == block[:-k]
        out[k:] |= flag[:-k] & near
        out[:-k] |= flag[k:] & near
    return pd.Series(out, index=data.index, name="icing")


def constant_values(values: pd.Series, min_records: int = 6, tolerance: float = 0.0, max_gap=None) -> pd.Series:
    """Mark a signal that does not change over ``min_records`` or more records in a row.

    Typical for a frozen or broken sensor and for a logger that repeats its last value. Do not
    use it on signals that are constant by nature (power limited to its rated value, a wind
    speed of zero in a calm, humidity at 100 %): mask these values first with ``where``.

    Args:
        values: Signal in time order. NaN is never marked and ends a run.
        min_records: Shortest run that is marked, at least 2.
        tolerance: Largest change between neighbours that still counts as constant.
        max_gap: As in `icing`.

    Returns:
        Boolean Series.

    Example:
        >>> constant_values(pd.Series([1.0, 5.0, 5.0, 5.0, 2.0]), min_records=3).tolist()
        [False, True, True, True, False]
    """
    if min_records < 2:
        raise ValueError("min_records must be at least 2")
    x = values.to_numpy(dtype=float)
    block = _same_run(values.index, max_gap)
    new_run = np.ones(len(x), dtype=bool)
    with np.errstate(invalid="ignore"):
        new_run[1:] = ~(np.abs(np.diff(x)) <= tolerance) | (block[1:] != block[:-1])
    run = np.cumsum(new_run)
    length = np.bincount(run, minlength=1)[run] if len(x) else np.zeros(0, dtype=int)
    return pd.Series((length >= min_records) & ~np.isnan(x), index=values.index, name=values.name)


def spikes(values: pd.Series, window: int = 13, factor: float = 6.0, min_deviation: float = 0.0) -> pd.Series:
    """Mark single values far away from their neighbours (Hampel filter).

    A value is marked if its distance from the running median exceeds ``factor`` times the
    robust standard deviation (1.4826 times the median absolute deviation) in the window **and**
    ``min_deviation``. Do not use it on wind directions, which jump at north.

    Args:
        values: Signal on a regular time grid. NaN is never marked.
        window: Number of records, odd and at least 5.
        factor: Threshold in robust standard deviations.
        min_deviation: Smallest distance that can be a spike, in the unit of the signal. Set it,
            otherwise tiny deviations are marked in very calm phases.

    Returns:
        Boolean Series.

    Example:
        >>> x = pd.Series([5.0, 5.2, 4.9, 5.1, 25.0, 5.0, 5.3, 4.8, 5.1])
        >>> spikes(x, window=5, min_deviation=2.0)[lambda f: f].index.tolist()
        [4]
    """
    if window < 5 or window % 2 == 0:
        raise ValueError("window must be odd and at least 5")
    x = values.astype(float)
    rolling = {"window": window, "center": True, "min_periods": window // 2 + 1}
    median = x.rolling(**rolling).median()
    # deviation of every value in a window from the median of that window
    padded = np.pad(x.to_numpy(), window // 2, constant_values=np.nan)
    if len(x):
        view = np.lib.stride_tricks.sliding_window_view(padded, window)
        dev = np.abs(view - median.to_numpy()[:, None])
        mad = pd.DataFrame(dev).median(axis=1).to_numpy()
    else:
        mad = np.zeros(0)
    distance = (x - median).abs().to_numpy()
    with np.errstate(invalid="ignore"):
        flag = (distance > factor * 1.4826 * mad) & (distance > min_deviation)
    return pd.Series(flag, index=values.index, name=values.name)
