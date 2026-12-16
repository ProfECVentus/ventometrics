# Getting started

## Install

```bash
pip install ventometrics
```

or, in a project managed with uv:

```bash
uv add ventometrics
```

## A first look at a measurement

The examples in this documentation use synthetic data, so they run without any file. With
your own data, read them with pandas first, for example
`df = pd.read_csv("mast.csv", index_col=0, parse_dates=True)`.

```python
import numpy as np
import pandas as pd
import ventometrics as vm
from ventometrics import synthetic

idx = pd.date_range("2025-01-01", "2025-12-31 23:50", freq="10min")
df = pd.DataFrame(
    {
        "ws_100": synthetic.weibull_series(idx, A=8.5, k=2.1, seed=1),
        "wd_96": synthetic.direction_series(idx, mean_dir=250.0, spread_deg=40.0, seed=2),
    }
)
df["ws_60"] = df["ws_100"] * (60 / 100) ** 0.18
df["temp"] = 10.0
df["pressure"] = 990.0

# overview per column, direction aware
print(vm.basic_stats(df, direction_columns=["wd_96"]).round(2))

# monthly availability and monthly means (months with less than 80 % data become NaN)
print(vm.availability(df["ws_100"]).round(3).head())
print(
    vm.resample(
        df,
        {"ws_100": "mean", "ws_60": "mean", "wd_96": "mean_dir", "temp": "mean", "pressure": "mean"},
        "1ME",
        min_coverage=0.8,
    ).head()
)
```

Some typical one liners:

```python
vm.weibull_fit(df["ws_100"])  # WeibullFit(A=..., k=...)
vm.mean_direction(df["wd_96"])  # vector mean direction
vm.std_direction(df["wd_96"])  # Yamartino standard deviation
vm.shear_exponent(df[["ws_60", "ws_100"]], [60, 100])
vm.air_density(df["temp"], df["pressure"])  # per record
vm.frequency_table(df["ws_100"], df["wd_96"])  # speed x direction, sums to 1
vm.momm(df["ws_100"])  # mean of monthly means
```

## How the functions are organised

Every module covers one topic. The most used functions are also available directly as
`vm.<function>`. Specialised modules are used with their name, for example
`vm.powercurve.aep_table(...)` or `from ventometrics import mcp`.

Continue with the guide for your task:

- [Data treatment](guide/data-treatment.md): coverage, gaps, corrections, two booms, filters.
- [Wind climate](guide/wind-climate.md): directions, distributions, shear, turbulence, density.
- [Long term correlation](guide/long-term.md): MCP with several methods.
- [Power performance](guide/power-performance.md): IEC 61400-12-1 step by step.
- [Site, obstacles and terrain](guide/site.md): IEC 61400-12-5.
