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
