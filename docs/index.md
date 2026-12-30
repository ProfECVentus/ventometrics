# ventometrics

Statistics for wind measurement time series, and the calculation steps of a power
performance test after IEC 61400-12-1.

ventometrics is a compendium of small, tested functions. They work directly on
**pandas Series, DataFrames and numpy arrays**. There is no own data container and no file
reader: you bring your data as it is, and every result is a plain pandas object or number.

```bash
pip install ventometrics
```

Python 3.10 or newer. Dependencies: numpy and pandas (2.2.1 or newer, pandas 3 supported).
Nothing else.

## What you can do with it

| Area | Modules | Guide |
|---|---|---|
| Clean and prepare data: resampling with minimum coverage, gaps, time shifts, logger clock jumps, recalibration, direction offsets, two booms, filtering, icing | `timeseries`, `clock`, `corrections`, `sensors`, `filters`, `summary` | [Data treatment](guide/data-treatment.md) |
| Describe the wind climate: direction statistics, Weibull, frequency table, shear, turbulence, air density | `direction`, `distribution`, `shear`, `turbulence`, `density` | [Wind climate](guide/wind-climate.md) |
| Long term correlation (MCP) | `mcp` | [Long term correlation](guide/long-term.md) |
| Power curve, AEP and uncertainty after IEC 61400-12-1 (2005, 2017, 2022), anemometer uncertainty and in-situ comparison (IEC 61400-50-1), site calibration (IEC 61400-12-3) | `powercurve`, `anemometer`, `sitecal`, `ppm` | [Power performance](guide/power-performance.md) |
| Measurement sector from turbines and obstacles, terrain assessment (IEC 61400-12-5) | `site` | [Site, obstacles and terrain](guide/site.md) |

The [reference](reference/index.md) lists every function with its arguments, units and
return values.

## Conventions

- **Units:** Wind speed m/s, direction degrees (meteorological: the direction the wind
  comes from, clockwise from north), temperature °C, pressure hPa, relative humidity %,
  power kW, density kg/m³.
- **Missing data:** NaN is ignored by all statistics. Nothing is filled or deleted silently.
- **Inputs keep their type:** A Series in gives a Series or a float out, a DataFrame in
  gives one result per column.
- **Your data stay unchanged:** Every function returns a new object.
- **Time:** Time series functions need a `DatetimeIndex`. Time zones are kept as they are.

## Quality

Every function is tested against an independent calculation or a published value: scipy,
numerical integration, the standard atmosphere, Tables E.3 and E.4 of IEC 61400-12-1:2022
and the results of the MEASNET proficiency test 26pp01 round 2. Property based tests check
rules that must hold for any input, for example that the mean direction turns with the
data. CI runs the tests on Python 3.10 to 3.14 with the newest and the oldest supported
library versions.
