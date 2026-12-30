# ventometrics

Statistics for wind measurement time series. A compendium of small, tested functions that
work directly on **pandas Series, DataFrames and numpy arrays**. No own data container and
no file readers: bring your data as it is.

```bash
pip install ventometrics
```

Documentation with guides and the full function reference: https://profecventus.github.io/ventometrics/

Requires Python 3.10 or newer, numpy and pandas (2.2.1 or newer, pandas 3 supported). Nothing else.

## Why another wind package

ventometrics is built for the daily work of a wind measurement lab: met mast and LiDAR time
series, data availability and gaps, direction statistics, turbulence after IEC 61400-1, rotor
equivalent wind speed, method of bins and site calibration after IEC 61400-12-1. It stays
small and pandas native on purpose.

Results are plain pandas objects and can be passed on to any other tool.

## What is in it

| Module | Functions |
|---|---|
| `direction` | Vector mean direction (optionally speed weighted), Yamartino standard deviation, sectors, veer, sector selection (`in_sector`), any statistic per sector |
| `distribution` | Weibull fits (WAsP, least squares, maximum likelihood), `WeibullFit` with pdf, cdf, mean and power density, speed histogram, speed x direction frequency table, Weibull per sector, power density |
| `shear` | Power law and log law (roughness length), each from the mean profile, pooled or per time step, per sector and per time of day (also month x hour), extrapolation |
| `density` | Air density after IEC 61400-12-1 incl. humidity, temperature, pressure and density at other heights with a lapse rate |
| `turbulence` | Turbulence intensity per speed bin, per sector (incl. representative TI at 15 m/s) and as month x hour table |
| `timeseries` | Resampling incl. direction statistics, per column statistics and minimum coverage, availability, mean of monthly means, diurnal and month x hour profiles, gaps, time shifts, merging of data sets with different resolution |
| `clock` | Logger clock jumps: shift from the stored difference, correction, check against a second logger |
| `sensors` | Sector ratio of two anemometers (mast shadow), selective average of two booms, choice by direction |
| `corrections` | Recalibration of anemometers, linear corrections, direction offsets, each for selectable time periods |
| `mcp` | Long term correlation: OLS, orthogonal regression, variance ratio, speed ratio, speed sort, multiple regression, with averaging, minimum coverage, per sector and with veer |
| `summary` | Overview per column (count, missing, mean, std, min, median, max), direction aware |
| `ppm` | Rotor equivalent wind speed weights and REWS (with veer), density normalisation, power coefficient, sector wise corrections, method of bins |
| `powercurve` | Power performance after IEC 61400-12-1 (2005, 2017, 2022): IEC bins, method of bins with category A, reported range, database check, AEP measured and extrapolated, sensitivity coefficients (wind speed, temperature, pressure, humidity, active and stall), combination of uncertainties per bin, AEP uncertainty (correlation model per edition), shear and veer method uncertainty |
| `anemometer` | Cup anemometer uncertainty (class, certificate, pre/post calibration drift) and in-situ comparison of IEC 61400-50-1 (binning options 1 and 2, gamma, sigma, delta, verdict) |
| `sitecal` | Site calibration after IEC 61400-12-3 and Annex C of IEC 61400-12-1 2005/2017: correction factors per direction and shear bin or per direction only, regression method, completeness, self consistency, change in correction |
| `site` | Measurement sector from neighbouring turbines and obstacles, obstacle relevance, terrain assessment (IEC 61400-12-5) |
| `filters` | Serial filtering with the number of rejected records per step, icing, constant values, spikes |
| `binning` | Bin index and centred bin edges |
| `synthetic` | Weibull wind speed and von Mises direction series for tests and teaching |

## Quick start

```python
import pandas as pd
import ventometrics as vm

df = pd.read_csv("mast.csv", index_col=0, parse_dates=True)  # your own data

vm.weibull_fit(df["ws_100"])  # WeibullFit(A=..., k=...)
vm.weibull_fit(df[["ws_100", "ws_80"]], "mle")  # one row per column
vm.mean_direction(df["wd_96"])  # vector mean in degrees
vm.std_direction(df["wd_96"])  # Yamartino
vm.shear_exponent(df[["ws_60", "ws_80", "ws_100"]], [60, 80, 100])
vm.air_density(df["temp"], df["pressure"], df["rh"])
vm.availability(df["ws_100"], period="1ME")  # fraction of valid samples per month
vm.resample(df["wd_96"], "mean_dir", "1h")  # hourly vector mean direction
vm.month_hour_table(df["ws_100"])  # 12 x 24 table
vm.basic_stats(df, direction_columns=["wd_96"])  # overview per column

# data treatment
ws = vm.recalibrate(df["ws_100"], 0.0462, 0.21, 0.04607, 0.2337, periods=("2025-03-01", None))
wd = vm.offset_direction(df["wd_96"], 12.0, periods=(None, "2025-05-10"))
monthly = vm.resample(df, {"ws_100": "mean", "wd_96": "mean_dir"}, "1ME", min_coverage=0.8)
vm.momm(df["ws_100"], min_coverage=0.8)  # mean of monthly means

# wind climate
vm.frequency_table(ws, wd, n_sectors=12)  # speed x direction, sums to 1
vm.weibull_by_sector(ws, wd)
vm.ti_by_sector(ws, df["ws_100_sd"], wd)
vm.shear_by_sector(df[["ws_60", "ws_80", "ws_100"]], [60, 80, 100], wd)
vm.sector_ratio(df["ws_100_n"], df["ws_100_s"], wd)  # mast shadow

# long term correlation
from ventometrics import mcp

model = mcp.correlate(era5["ws"], ws, "orthogonal", period="1D", min_coverage=0.8, ref_dir=era5["wd"], n_sectors=12)
model.sectors  # slope, offset, n, r2 per sector
long_term = mcp.synthesize(model, era5["ws"], era5["wd"])
```

Inputs keep their type: a Series in gives a Series or a float out, a DataFrame in gives one
result per column.

## Power performance (IEC 61400-12-1)

The functions follow the calculation steps of the standard. Where the editions differ, an
argument selects the edition's rule.

| Topic | 2005 (Ed. 1) | 2017 (Ed. 2) | 2022 (Ed. 3 and sub standards) |
|---|---|---|---|
| Bins, completeness, reported range, database duration | yes | yes | yes |
| Air density | dry air (`rel_humidity=0`) | with humidity | with humidity |
| Normalisation (active power control / stall) | yes | yes | yes |
| AEP measured / extrapolated, 95 % rule | yes | yes | yes |
| AEP uncertainty | `correlation="full"` | `correlation="components"` | `correlation="components"` (E.58) |
| Sensitivity coefficients | yes | yes | yes |
| Shear and veer method uncertainty | no such term | yes | yes |
| Anemometer class, calibration, drift, in-situ comparison | class and calibration | class and calibration | IEC 61400-50-1 incl. in-situ |
| Site calibration | direction only ratios | ratios with shear, regression | IEC 61400-12-3 Method 1, self consistency, u_coc |
| Obstacles and neighbouring turbines | yes (Annex A) | yes (Annex A) | IEC 61400-12-5 incl. Table 3 |
| Terrain assessment | own limits needed | own limits needed | IEC 61400-12-5 Table 5 built in |

Not covered: turbulence normalisation (Annex M), remote sensing (IEC 61400-50-2,
IEC 61400-50-3), nacelle anemometry (IEC 61400-12-2), interpolation of incomplete bins.
The terrain limits of 2005 and 2017 can be passed as `limits` to
`site.terrain_assessment`.

The implementation is checked against the MEASNET proficiency test 26pp01 round 2
(AEP, AEP uncertainty, sensitivity coefficients, anemometer uncertainties, measurement
sector) and against Tables E.3 and E.4 of IEC 61400-12-1:2022.

## Conventions

- **Units:** Wind speed in m/s, direction in degrees (meteorological, direction the wind
  comes from), temperature in °C, pressure in hPa, humidity in %.
- **Missing data:** NaN is ignored by all statistics. Nothing is filled or deleted silently.
- **Time:** Time series functions need a `DatetimeIndex`. Time zones are left as they are.

## Development

```bash
git clone https://github.com/ProfECVentus/ventometrics.git
cd ventometrics
uv sync --extra dev --extra docs
uv run pytest                                  # quick: about 100 random cases per property
HYPOTHESIS_PROFILE=thorough uv run pytest      # thorough: 1000 per property
uv run ruff check . && uv run ruff format --check .
```

The test suite has four layers, all with synthetic data:

- **Reference tests:** Results are compared with independent calculations (scipy, numerical
  integration) and published values (standard atmosphere, IEC formulas).
- **Property tests:** [Hypothesis](https://hypothesis.readthedocs.io) generates thousands of random
  inputs and checks rules that must always hold (rotation invariance of direction statistics,
  scale equivariance of Weibull fits, REWS weights sum to one, ...).
- **Input tests:** Lists, arrays, Series and DataFrames give identical numbers. NaN, empty data and
  calms are handled without crashes or warnings.
- **Doctests:** The examples in the docstrings are executed.
- **Documentation examples:** Every Python example in `docs/` is executed, so the guides never
  go out of date.

To preview the documentation locally: `uv run mkdocs serve`, then open http://127.0.0.1:8000.

Every warning counts as an error, and test coverage must stay at 95 % or more. CI runs on
Python 3.10 to 3.14, with the newest and with the oldest supported library versions, and tests the
built wheel separately.

## AI assistance

ventometrics is developed with AI assistance (Claude Code). The scope, the methods and the
choice of standards come from the maintainer with more than 20 years of experience in wind
measurement and power performance testing. Every function is reviewed before it is merged and
must pass the reference tests described above: results are checked against independent
calculations and published values, not against the AI's own output. The instructions the
assistant works with are in [CLAUDE.md](CLAUDE.md).

Found a result that does not match the standard or your own calculation? Please open an issue
with a minimal example.

## Licence

MIT, see [LICENSE](LICENSE).
