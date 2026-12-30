# Data treatment

Everything needed before an analysis: how complete the data are, how to average them, how
to correct sensors, and how to filter records with a traceable count.

All examples on this page build on this synthetic data set: one year of 10 minute data with
two anemometers at 100 m on booms pointing north and south.

```python
import numpy as np
import pandas as pd
import ventometrics as vm
from ventometrics import synthetic

idx = pd.date_range("2025-01-01", "2025-12-31 23:50", freq="10min")
wd = synthetic.direction_series(idx, 240.0, 60.0, seed=2)
ws = synthetic.weibull_series(idx, 8.0, 2.0, seed=1)
df = pd.DataFrame({"ws_n": ws, "ws_s": 1.01 * ws, "wd": wd})
df.loc["2025-03-10":"2025-03-25", "ws_n"] = np.nan  # a gap in March
```

## Overview and availability

`vm.basic_stats` gives count, missing, mean, standard deviation, minimum, median and maximum
per column. For direction columns the mean is the vector mean and the standard deviation
the Yamartino value.

```python
vm.basic_stats(df, direction_columns=["wd"])
```

`vm.availability` gives the share of valid records per period. The first and the last
period count against their full length: a month measured on 10 of 31 days shows about 0.32.

```python
avail = vm.availability(df["ws_n"], period="1ME")
gaps = vm.find_gaps(df["ws_n"])  # start, end, number of records and duration of every gap
```

## Averaging with minimum coverage

`vm.resample` averages to a coarser period. `min_coverage` sets periods with too little data
to NaN, so a poorly covered month does not bias the result. Directions are averaged as
vectors with `"mean_dir"` (and `"std_dir"` gives the Yamartino standard deviation per period).
A dict sets the statistic per column.

```python
monthly = vm.resample(df, {"ws_n": "mean", "ws_s": "mean", "wd": "mean_dir"}, "1ME", min_coverage=0.8)
hourly_dir_std = vm.resample(df["wd"], "std_dir", "1h")
```

`vm.momm` gives the mean of monthly means: monthly means are averaged per calendar month,
then the 12 values are averaged weighted with the days per month. It removes the seasonal
bias of a measurement that does not cover whole years.

```python
vm.momm(df["ws_s"], min_coverage=0.8)
```

Other time tools:

- `vm.diurnal_profile` and `vm.month_hour_table`: Diurnal cycle and 12 x 24 table.
- `vm.offset_timestamps(data, "1h", periods=...)`: Shift timestamps, for example after a
  wrong logger clock. Raises an error if the shift makes timestamps collide.
- `vm.merge_by_period(a, b, "1h")`: Bring two data sets of different resolution onto one
  period, each with its own statistic and minimum coverage.

## Logger clock jumps

A logger that synchronises with a wrong time server can jump by a whole hour. Joined with a
second logger, wind speed and power then belong to different hours. Many loggers store the size
of their **last adjustment**. A negative value means that the clock was set back and the
following records need a positive shift. A positive value means that the clock was set right
again, so these records are correct.

```python
import numpy as np
from ventometrics import clock

rng = np.random.default_rng(4)
true_time = pd.date_range("2025-01-01", periods=1000, freq="10min")
wind = pd.Series(8 + rng.normal(0, 1, 1000), index=true_time)
power = 200 * wind + rng.normal(0, 50, 1000)  # second logger with a correct clock

adjustment = np.zeros(1000)  # ms, as stored by the first logger
adjustment[300:450] = -3.6e6  # set back by one hour
adjustment[450:500] = 3.6e6  # set right again
stamps = true_time + pd.to_timedelta(np.where(adjustment < 0, -1, 0), unit="h")
logged = pd.Series(wind.to_numpy(), index=stamps)

shift = clock.shift_from_difference(pd.Series(adjustment))
print(clock.shift_correlation(logged.iloc[300:450], power))  # highest at +1 h: these need the shift
print(clock.shift_correlation(logged.iloc[450:500], power))  # highest at 0 h: these are right
corrected = clock.shift_clock(logged, shift)
```

Always run the check for the corrected and for the other records. `vm.flag_periods(flag)` lists
the corrected periods for the report.

## Corrections for selected periods

The correction functions return a corrected copy. With `periods` they act only on part of
the series: one `(start, end)` pair or a list of pairs, start included, end not, either may
be None.

```python
# the logger had a generic calibration until the sensor was exchanged on 1 June
ws_corr = vm.recalibrate(
    df["ws_n"], old_slope=0.0462, old_offset=0.21, new_slope=0.04607, new_offset=0.2337, periods=(None, "2025-06-01")
)

# the vane was 12 degrees off north until it was realigned on 10 May
wd_corr = vm.offset_direction(df["wd"], 12.0, periods=(None, "2025-05-10"))

# any linear correction, for example a site specific factor
ws_scaled = vm.apply_linear(df["ws_s"], slope=0.995, offset=0.0)
```

`vm.in_sector(wdir, start, end)` marks directions in a sector (also through north), for
example the dead band of a vane, so you can flag rather than delete them.

## Two anemometers at one height

`vm.sector_ratio` gives the ratio of the two sensors per direction sector. The mast shadow
shows up as a peak and a dip, and the sectors in between show the relative calibration.

```python
ratio = vm.sector_ratio(df["ws_n"], df["ws_s"], df["wd"], n_sectors=36)
```

`vm.selective_average` combines both: the mean where both are free, the undisturbed sensor
where one is in the mast shadow. `vm.sensors.combine_by_direction` chooses one sensor by
direction instead.

```python
ws_combined = vm.selective_average(df["ws_n"], df["ws_s"], df["wd"], boom_dir_1=0.0, boom_dir_2=180.0)
```

## Marking faulty records

These rules return a boolean Series, True where a record looks wrong. Nothing is deleted.

```python
from ventometrics import filters

frozen = filters.constant_values(df["ws_n"], min_records=6)
outlier = filters.spikes(df["ws_n"], window=13, min_deviation=8.0)
print(vm.flag_periods(frozen | outlier))
```

`filters.icing` needs temperature, relative humidity and the mean and standard deviation of the
cup anemometers. An event starts with a standstill in cold and humid air and extends over the
neighbouring records in which two anemometers deviate or the shear is inverted.

```python
winter = pd.DataFrame(
    {"temp": -1.0, "rh": 98.0, "a": 7.0, "a_sd": 0.7, "b": 7.0, "b_sd": 0.7, "low": 6.0},
    index=pd.date_range("2025-01-10", periods=100, freq="10min"),
)
winter.loc[winter.index[40:50], ["a", "a_sd"]] = 0.0  # iced and standing still
winter.loc[winter.index[50:55], "a"] = 5.5  # thawing, too slow
ice = filters.icing(
    winter,
    temperature="temp",
    humidity="rh",
    anemometers=[("a", "a_sd"), ("b", "b_sd")],
    pairs=[("a", "b")],
    shear_pair=("a", "low"),
    max_gap="10min",
)
print(vm.flag_periods(ice))
```

The limits are a convention, no standard prescribes them. Compare the events with the time
series of your site.

## Filtering with a count per step

`vm.filters.serial_filter` applies filters one after the other and counts only the records
rejected among those left by the previous steps, so no record is counted twice. The report
is ready for a test report or a round robin workbook.

```python
from ventometrics import filters

valid, report = filters.serial_filter(
    df,
    [
        ("outside sector", lambda d: vm.in_sector(d["wd"], 200.0, 290.0)),
        ("missing speed", lambda d: d["ws_n"].notna()),
        ("speed range", lambda d: filters.within(d["ws_n"], 4.0, 16.0)),
    ],
)
print(report)
```
