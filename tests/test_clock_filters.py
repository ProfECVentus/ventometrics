"""Tests for the clock module and the rules in filters (synthetic values only)."""

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

import ventometrics as vm
from ventometrics import clock, filters

HOUR = pd.Timedelta("1h")


def two_loggers(n=2000, seed=1):
    """Wind speed and power of two loggers with a common true time."""
    rng = np.random.default_rng(seed)
    t = pd.date_range("2025-01-01", periods=n, freq="10min")
    v = pd.Series(8 + np.cumsum(rng.normal(0, 0.3, n)) * 0.2 + rng.normal(0, 0.5, n), index=t)
    p = 200 * v + pd.Series(rng.normal(0, 40, n), index=t)
    return v, p


# ---------------------------------------------------------------- clock


def test_shift_from_difference():
    ms = pd.Series([0.0, 25.0, -3.6e6, -3.61e6, -7.2e6, 3.6e6, -1.8e6, np.nan])
    h = clock.shift_from_difference(ms) / HOUR
    assert h.tolist() == [0, 0, 1, 1, 2, 0, 0, 0]  # half an hour is no multiple of the step
    assert (clock.shift_from_difference(ms, sign="positive") / HOUR).tolist() == [0, 0, 0, 0, 0, -1, 0, 0]
    assert (clock.shift_from_difference(ms, sign="both") / HOUR).tolist() == [0, 0, 1, 1, 2, -1, 0, 0]
    seconds = clock.shift_from_difference(pd.Series([-3600.0]), unit="s")
    assert seconds.iloc[0] == HOUR
    for bad in ({"sign": "x"}, {"step": "0h"}, {"tolerance": "40min"}, {"tolerance": "-1min"}):
        with pytest.raises(ValueError):
            clock.shift_from_difference(ms, **bad)


def test_clock_jump_is_repaired_and_proved():
    """A clock jumps back by 1 h for some time and forward again: the series must be recovered."""
    v, p = two_loggers()
    stamp, diff = pd.Series(v.index.to_numpy(copy=True)), pd.Series(0.0, index=range(len(v)))
    stamp.iloc[500:800] -= HOUR  # wrong until the next synchronisation
    diff.iloc[500:800] = -3.6e6
    diff.iloc[800:900] = 3.6e6  # last adjustment was +1 h, these records are right
    logged = pd.Series(v.to_numpy(), index=pd.DatetimeIndex(stamp.to_numpy()))
    assert logged.index.has_duplicates

    wrong, after = logged.iloc[500:800], logged.iloc[800:900]
    assert clock.shift_correlation(wrong, p).idxmax() == HOUR
    assert clock.shift_correlation(after, p).idxmax() == pd.Timedelta(0)

    fixed = clock.shift_clock(logged, clock.shift_from_difference(diff))
    pd.testing.assert_series_equal(fixed, v, check_freq=False)
    assert clock.shift_correlation(fixed, p).idxmax() == pd.Timedelta(0)
    # correcting both signs would move right records
    both = clock.shift_clock(logged, clock.shift_from_difference(diff, sign="both"))
    assert not both.equals(v)


def test_shift_clock_collisions():
    t = pd.DatetimeIndex(["2025-01-01 01:00", "2025-01-01 00:00", "2025-01-01 02:00"], name="t")
    df = pd.DataFrame({"a": [1, 2, 3]}, index=t)
    shift = pd.to_timedelta([0, 1, 0], unit="h")
    assert clock.shift_clock(df, shift)["a"].tolist() == [3]
    assert clock.shift_clock(df, shift, "first")["a"].tolist() == [1, 3]
    with pytest.raises(ValueError, match="collide"):
        clock.shift_clock(df, shift, "raise")
    with pytest.raises(ValueError, match="per record"):
        clock.shift_clock(df, shift[:2])
    with pytest.raises(ValueError, match="collisions"):
        clock.shift_clock(df, shift, "x")
    moved = clock.shift_clock(df, "1h")
    assert moved.index.name == "t" and moved.index.min() == pd.Timestamp("2025-01-01 01:00")
    with pytest.raises(ValueError, match="unique"):
        clock.shift_correlation(pd.Series(1.0, index=t.append(t)), pd.Series(1.0, index=t))


@given(st.integers(-5, 5), st.integers(0, 100))
def test_shift_correlation_finds_any_offset(hours, seed):
    v, p = two_loggers(400, seed)
    moved = v.copy()
    moved.index = v.index - hours * HOUR
    trial = [f"{h}h" for h in range(-6, 7)]
    assert clock.shift_correlation(moved, p, trial).idxmax() == hours * HOUR


# ---------------------------------------------------------------- icing


def cold_mast(n=60):
    t = pd.date_range("2025-01-01", periods=n, freq="10min")
    df = pd.DataFrame({"T": 0.0, "RH": 99.0, "a": 8.0, "a_sd": 0.8, "b": 8.0, "b_sd": 0.8, "low": 7.0}, index=t)
    return df


ARGS = {
    "temperature": "T",
    "humidity": "RH",
    "anemometers": [("a", "a_sd"), ("b", "b_sd")],
    "pairs": [("a", "b")],
    "shear_pair": ("a", "low"),
}


def grow_reference(d, margin=3):
    """Independent calculation: grow from the start records one neighbour at a time."""
    wet = (d["T"] < 2) & (d["RH"] >= 95)
    still = ((d["a_sd"] < 0.01) & (d["a"] < 0.5)) | ((d["b_sd"] < 0.01) & (d["b"] < 0.5))
    odd = still | ((d["a"] / d["b"] - 1).abs() > 0.05) | (d["a"] / d["low"] < 0.85)
    flag, suspect = (wet & still).tolist(), (wet & odd).tolist()
    changed = True
    while changed:
        changed = False
        for i in range(len(flag)):
            near = (i > 0 and flag[i - 1]) or (i + 1 < len(flag) and flag[i + 1])
            if not flag[i] and suspect[i] and near:
                flag[i] = changed = True
    return [any(flag[max(0, i - margin) : i + margin + 1]) for i in range(len(flag))]


def test_icing_event():
    d = cold_mast()
    d.loc[d.index[20:25], ["a", "a_sd"]] = 0.0, 0.0  # standstill
    d.loc[d.index[25:30], "a"] = 7.0  # thawing: deviates from b
    d.loc[d.index[40:45], "a"] = 7.0  # deviates without a standstill before
    f = filters.icing(d, **ARGS)
    assert f[f].index.tolist() == d.index[17:33].tolist()
    assert f.tolist() == grow_reference(d)
    warm = d.assign(T=5.0)
    assert not filters.icing(warm, **ARGS).any()
    dry = d.assign(RH=50.0)
    assert not filters.icing(dry, **ARGS).any()
    assert filters.icing(dry, **{**ARGS, "humidity": None}).equals(f)


def test_icing_stops_at_a_gap():
    d = cold_mast()
    d.loc[d.index[20:25], ["a", "a_sd"]] = 0.0, 0.0
    d.loc[d.index[25:30], "a"] = 7.0
    gap = d.drop(d.index[25])  # one record is missing
    assert filters.icing(gap, **ARGS).sum() == 15
    f = filters.icing(gap, **ARGS, max_gap="10min")
    assert f[f].index.tolist() == d.index[17:25].tolist()
    with pytest.raises(TypeError):
        filters.icing(gap.reset_index(drop=True), **ARGS, max_gap="10min")


@given(st.integers(0, 10_000))
def test_icing_against_reference(seed):
    rng = np.random.default_rng(seed)
    d = cold_mast(40)
    d["T"] = np.where(rng.random(40) < 0.8, 0.0, 5.0)
    d["a"] = rng.choice([0.0, 7.0, 8.0], 40)
    d["a_sd"] = np.where(d["a"] == 0, 0.0, 0.8)
    assert filters.icing(d, **ARGS).tolist() == grow_reference(d)


# ---------------------------------------------------------------- constant values and spikes


def test_constant_values():
    x = pd.Series([1, 1, 2, 2, 2, np.nan, np.nan, np.nan, 3, 3, 3.05], dtype=float)
    assert np.flatnonzero(filters.constant_values(x, 3)).tolist() == [2, 3, 4]
    assert np.flatnonzero(filters.constant_values(x, 3, tolerance=0.1)).tolist() == [2, 3, 4, 8, 9, 10]
    assert filters.constant_values(x.iloc[:0], 3).empty
    with pytest.raises(ValueError):
        filters.constant_values(x, 1)
    t = pd.DatetimeIndex(["2025-01-01 00:00", "2025-01-01 00:10", "2025-01-01 05:00", "2025-01-01 05:10"])
    y = pd.Series(4.0, index=t)
    assert filters.constant_values(y, 3).all() and not filters.constant_values(y, 3, max_gap="10min").any()


def test_spikes():
    rng = np.random.default_rng(2)
    x = pd.Series(8 + np.sin(np.arange(500) / 30) + rng.normal(0, 0.2, 500))
    x.iloc[[50, 300]] += [15.0, -7.0]
    x.iloc[100:103] = np.nan
    f = filters.spikes(x, min_deviation=2.0)
    assert np.flatnonzero(f).tolist() == [50, 300]
    assert not filters.spikes(x, min_deviation=20.0).any()
    assert filters.spikes(x.iloc[:0]).empty
    for w in (3, 6):
        with pytest.raises(ValueError):
            filters.spikes(x, window=w)


@given(st.floats(-50, 50), st.floats(0.1, 10))
def test_spikes_do_not_depend_on_offset_and_scale(offset, scale):
    x = pd.Series(np.random.default_rng(3).normal(0, 1, 100))
    x.iloc[40] = 30.0
    assert filters.spikes(x * scale + offset).tolist() == filters.spikes(x).tolist()


def test_flag_periods():
    t = pd.date_range("2025-01-01", periods=6, freq="10min")
    f = pd.Series([True, True, False, True, None, False], index=t, dtype="boolean")
    out = vm.flag_periods(f)
    assert out["records"].tolist() == [2, 1]
    assert out["start"].tolist() == [t[0], t[3]] and out["end"].tolist() == [t[1], t[3]]
    assert vm.flag_periods(f & False).empty
    assert len(vm.flag_periods(f, max_gap="20min")) == 1
