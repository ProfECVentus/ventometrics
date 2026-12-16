# Wind climate

Statistics that describe the wind at a site: directions, distributions, shear, turbulence
and air density.

```python
import numpy as np
import pandas as pd
import ventometrics as vm
from ventometrics import synthetic

idx = pd.date_range("2025-01-01", "2025-12-31 23:50", freq="10min")
ws100 = synthetic.weibull_series(idx, 8.5, 2.1, seed=1) + 0.3
wd = synthetic.direction_series(idx, 250.0, 50.0, seed=2)
heights = [40, 60, 80, 100]
profile = pd.DataFrame({h: ws100 * (h / 100) ** 0.18 for h in heights}, index=idx)
sd100 = 0.12 * ws100
```

## Directions

- `vm.mean_direction(wd)`: Vector mean. With `wspd` the speed weighted mean.
- `vm.std_direction(wd)`: Standard deviation after Yamartino (1984), handles the 0/360 wrap.
- `vm.direction_difference(a, b)`: Signed difference in [-180, 180), for example veer.
- `vm.sector_index(wd, 12)`: Sector number, sector 0 centred on north.
- `vm.sector_statistics(values, wd, 12, "mean")`: Any statistic per sector, with count and
  frequency.

```python
vm.mean_direction(wd), vm.std_direction(wd)
per_sector = vm.sector_statistics(pd.DataFrame({"ws": ws100, "ti": sd100 / ws100}), wd, 12)
```

## Distributions

`vm.weibull_fit` fits A and k with three methods: `"wasp"` (keeps the mean energy and the
probability of exceeding the mean speed, as WAsP), `"ls"` (least squares on the linearised
distribution) and `"mle"` (maximum likelihood). A DataFrame gives one fit per column.

```python
fit = vm.weibull_fit(ws100, "wasp")
fit.A, fit.k, fit.mean, fit.power_density(rho=1.225)
vm.weibull_fit(profile, "mle")  # one row per height
```

The frequency table of speed and direction is the table behind a wind rose. With
`normalize="sector"` every sector sums to 1, as in a WAsP TAB file.

```python
table = vm.frequency_table(ws100, wd, bin_width=1.0, n_sectors=12)
by_sector = vm.weibull_by_sector(ws100, wd, n_sectors=12)  # frequency, A, k per sector
hist = vm.speed_histogram(ws100)
```

## Shear

Power law: `vm.shear_exponent` fits alpha from the mean profile (`"mean"`), all complete
rows at once (`"pooled"`) or per time step (`"timeseries"`). Log law: `vm.roughness_length`
with the same methods. Both can be resolved by sector or by time of day.

```python
alpha = vm.shear_exponent(profile, heights)
z0 = vm.roughness_length(profile, heights)
alpha_sector = vm.shear_by_sector(profile, heights, wd, n_sectors=12)
alpha_hour = vm.shear_by_time_of_day(profile, heights)  # 24 values
alpha_table = vm.shear_by_time_of_day(profile, heights, by_month=True)  # 12 x 24

v_hub = vm.extrapolate(profile[100], 100, 120, alpha)  # power law
v_hub_log = vm.extrapolate_log(profile[100], 100, 120, z0)  # log law
```

## Turbulence

```python
ti = vm.turbulence_intensity(ws100, sd100, min_speed=3.0)
per_bin = vm.ti_by_speed_bin(ws100, sd100)  # incl. representative TI (IEC 61400-1)
per_sector = vm.ti_by_sector(ws100, sd100, wd)  # incl. representative TI at 15 m/s
table = vm.ti_month_hour(ws100, sd100)  # 12 x 24
```

## Air density and height corrections

`vm.air_density` follows IEC 61400-12-1 (with humidity; set `rel_humidity=0` for the dry air
formula of the 2005 edition). Pressure, temperature and density can be moved to another
height, with a lapse rate in K/m.

```python
rho = vm.air_density(temp_c=8.0, pressure_hpa=985.0, rel_humidity=70.0)
p_hub = vm.pressure_at_height(985.0, 8.0, from_height=2.0, to_height=120.0, lapse_rate=-0.0065)
t_hub = vm.temperature_at_height(8.0, 2.0, 120.0)
rho_hub = vm.density_at_height(rho, 8.0, 2.0, 120.0)
```
