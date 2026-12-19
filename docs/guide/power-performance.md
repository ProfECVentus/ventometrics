# Power performance (IEC 61400-12-1)

This guide follows the calculation of a power performance test from the filtered 10 minute
records to the power curve, the AEP and their uncertainty. The functions implement the steps
of IEC 61400-12-1 in its editions 2005 (Ed. 1), 2017 (Ed. 2) and 2022 (Ed. 3) and of the sub
standards that Ed. 3 refers to (IEC 61400-50-1, IEC 61400-12-3, IEC 61400-12-5).

## Which edition

The core is the same in all editions. Where they differ, an argument selects the rule.

| Topic | 2005 | 2017 | 2022 |
|---|---|---|---|
| Bins, completeness, reported range, database duration | yes | yes | yes |
| Air density | dry air (`rel_humidity=0`) | with humidity | with humidity |
| Normalisation (active power control / stall) | yes | yes | yes |
| AEP measured / extrapolated, 95 % rule | yes | yes | yes |
| AEP uncertainty | `correlation="full"` | `correlation="components"` | `correlation="components"` (E.58) |
| Sensitivity coefficients | yes | yes | yes |
| Shear and veer method uncertainty | not in the standard | yes | yes |
| Anemometer class and calibration uncertainty | yes | yes | IEC 61400-50-1 |
| In-situ comparison | not in the standard | not in the standard | IEC 61400-50-1 clause 9 |
| Site calibration | direction only ratios | ratios with shear, regression | IEC 61400-12-3 |
| Obstacles and neighbouring turbines | Annex A | Annex A | IEC 61400-12-5 |
| Terrain assessment | pass your limits | pass your limits | IEC 61400-12-5 Table 5 built in |
| Turbulence normalisation | not in the standard | Annex M, `u_M,tinorm` in `u_M` (E.60) | Annex M, `u_M,Tinorm` directly in (E.7) |

Not covered yet: remote sensing (IEC 61400-50-2 and
50-3), nacelle anemometry (IEC 61400-12-2), interpolation of incomplete bins.

## Example data

Synthetic records of a 2 MW turbine with active power control, already filtered (see
[Data treatment](data-treatment.md) for `serial_filter`).

```python
import numpy as np
import pandas as pd
import ventometrics as vm
from ventometrics import powercurve as pc, anemometer as an

rng = np.random.default_rng(1)
n = 3000
rec = pd.DataFrame(
    {
        "v": rng.uniform(1.8, 20.0, n),  # top mounted cup anemometer at hub height, m/s
        "temp": rng.normal(12, 4, n),
        "pressure": rng.normal(965, 5, n),
        "rh": rng.uniform(50, 90, n),
    }
)
# shear: side mounted anemometers near the top (78 m) and near the lower tip (40 m)
rec["v_side_up"] = rec["v"] * (78 / 80) ** 0.12
rec["v_side_low"] = rec["v"] * (40 / 80) ** 0.12
true_curve = lambda v: np.clip(2000 * ((v - 3.0) / 9.0) ** 3, -20, 2000)
rec["p"] = true_curve(rec["v"]) + rng.normal(0, 30, n)
```

## 1. Air density and normalisation

Air density per record (Eq. 12 in Ed. 3), then the wind speed normalised to the reference
density (Eq. 14, active power control). For stall regulated turbines normalise the power
with `pc.normalise_power` instead. Pressure measured below hub height can be moved up with
`vm.pressure_at_height`.

```python
RHO_0 = 1.16
rec["rho"] = vm.air_density(rec["temp"], rec["pressure"], rec["rh"])
rec["vn"] = vm.ppm.normalise_to_density(rec["v"], rec["rho"], RHO_0)
rec["alpha"] = vm.sitecal.shear_exponent_pair(
    rec["v_side_up"], rec["v_side_low"], 78.0, 40.0, mounting=("side", "side")
)
```

The shear exponent comes from the **side mounted** anemometers, not from the top mounted
hub height anemometer. Top and side mounted cups see different mast and boom distortion, and
mixing them puts that difference into the exponent, and from there into the shear bins of
the site calibration and the shear uncertainty. The code cannot tell which anemometer a
column comes from. Pass `mounting`: with `("top", "side")` or `("top", "top")` the function
stops with an error instead of returning a wrong exponent.

## 2. Method of bins and database

`pc.power_curve_bins` bins on the normalised speed (bins of 0.5 m/s centred on multiples of
0.5 m/s) and gives per bin the mean speed and power (Eq. 15, 16), the standard deviation
of the power and the category A uncertainty `s_p` (E.9, E.10). `extra` carries further bin
means that the uncertainty needs later.

```python
bins = pc.power_curve_bins(
    rec["vn"],
    rec["p"],
    extra={
        "v_meas": rec["v"],
        "temp": rec["temp"],
        "pressure": rec["pressure"],
        "rh": rec["rh"],
        "rho": rec["rho"],
        "alpha": rec["alpha"],
    },
)
curve = pc.reported_bins(bins)  # first complete bin up to the first incomplete one
check = pc.database_check(bins, rated_power=2000.0, cut_in=3.0)
check["ok"], check["hours"], check["v_needed_high"]
```

Power coefficient (Eq. 20), with the power in W:

```python
curve = curve.assign(cp=vm.ppm.power_coefficient(curve["p"] * 1000, curve["v"], RHO_0, diameter=90.0))
```

## 3. Uncertainty of the power curve

The category B uncertainty is the root sum of squares of each component times its
sensitivity coefficient (E.56 in Ed. 3). `pc.combine_bin_uncertainty` does the combination;
the building blocks come from the functions below.

**Sensitivities.** `pc.sensitivity_wind_speed` with `scheme="central"` for the power curve
(Table E.2), `pc.sensitivity_air` for temperature (kW/K), pressure (kW/hPa) and humidity
(kW/%RH), derived from the IEC density formula.

```python
c_v = pc.sensitivity_wind_speed(curve["v"], curve["p"], scheme="central")
air = pc.sensitivity_air(c_v, curve["v"], curve["temp"], curve["pressure"], curve["rh"])
```

**Wind speed components.** Anemometer class (IEC 61400-50-1), calibration, mounting, terrain,
and the air density method term:

```python
v = curve["v"].to_numpy()
u_class = an.class_uncertainty(1.5, v)  # class 1.5A
u_cal = np.full(v.size, 0.05)  # from the certificate, see below
u_mnt = 0.005 * v  # single top mounted
u_terrain = 0.02 * v  # flat terrain, no site calibration
u_ad = pc.u_air_density_method(curve["v_meas"], curve["v"])
u_v = np.sqrt(u_class**2 + u_cal**2 + u_mnt**2 + u_terrain**2 + u_ad**2)
```

**Method components** (Ed. 2 and 3): shear and veer over the rotor, from virtual heights
on the rotor disc (E.11.2):

```python
f_shear = pc.shear_factor(curve["alpha"].to_numpy(), hub_height=80.0, diameter=90.0)
f_veer = pc.veer_factor(40.0, hub_height=80.0, diameter=90.0)  # 40 deg per 100 m default
u_method = np.hypot(pc.method_uncertainty(f_shear, v), pc.method_uncertainty(f_veer, v))
```

**Combination per bin:**

```python
u_power = np.hypot(0.0035 / np.sqrt(3) * curve["p"], 0.003 * 2000 / np.sqrt(3))  # CTs and transducer
unc = pc.combine_bin_uncertainty(
    curve["s_p"],
    {
        "u_p": u_power,
        "u_v": (c_v, u_v),
        "u_t": (air["c_t"], 0.5),  # K
        "u_b": (air["c_b"], 0.3),  # hPa
        "u_rh": (air["c_rh"], 3.0),  # %RH
        "u_m": (c_v, u_method),
    },
)
unc[["type_a", "type_b", "combined"]].head()
```

## 4. AEP and its uncertainty

```python
aep = pc.aep_table(curve["v"], curve["p"], cut_out=25.0)  # 4 to 11 m/s, measured, extrapolated, complete
```

For the AEP uncertainty use the backward difference for `c_V` (Table E.2 note) and pass the
same components. `correlation="components"` is E.58 of Ed. 2 and 3 (each category B
component fully correlated between bins, components independent). `correlation="full"`
is the simpler model of Ed. 1.

```python
c_v_aep = pc.sensitivity_wind_speed(curve["v"], curve["p"], scheme="backward")
air_aep = pc.sensitivity_air(c_v_aep, curve["v"], curve["temp"], curve["pressure"], curve["rh"])
comps = {
    "u_p": u_power,
    "u_v": (c_v_aep, u_v),
    "u_t": (air_aep["c_t"], 0.5),
    "u_b": (air_aep["c_b"], 0.3),
    "u_rh": (air_aep["c_rh"], 3.0),
    "u_m": (c_v_aep, u_method),
}
u_aep = pc.aep_uncertainty(curve["v"], 8.0, curve["s_p"], comps, correlation="components")
u_aep["total"] / aep.loc[8, "aep_measured"]  # relative uncertainty at 8 m/s
```

## Turbulence normalisation (Annex M)

`vm.tinorm` normalises the power to a reference turbulence intensity (10 % unless agreed
otherwise, 9.1.6). It builds the zero turbulence power curve from the records (M.3), then
moves every record with Equation (M.2). Pass the density normalised wind speed for active
power control, the normalised power for stall regulation. Use the data before any shear
correction (M.3) and bin the normalised power against the final wind speed (M.4).

```python
from ventometrics import tinorm

rec["ti"] = rng.uniform(0.05, 0.20, n)  # measured sigma / v of the hub height anemometer
area = np.pi * 45.0**2
zero = tinorm.zero_ti_power_curve(rec["vn"], rec["p"], rec["ti"], area=area, rho_ref=RHO_0)
zero.converged, zero.iterations, round(zero.cp_max, 3)
rec["p_ti"] = tinorm.normalise_turbulence(rec["vn"], rec["p"], rec["ti"], 0.10, curve=zero)
```

Its uncertainty per bin (E.11.4): the difference between the curves with and without
normalisation divided by the square root of 3. Without normalisation use
`normalised=False`, which compares the curves at 5 % and 15 % (M.5). In Ed. 3 the result goes
into the bin uncertainty as a power; in Ed. 2 it is part of the method term `u_M`.

```python
u_ti = tinorm.tinorm_uncertainty(rec["vn"], rec["p"], rec["ti"], area=area, rho_ref=RHO_0, curve=zero)
u_ti[["bin_centre", "p_a", "p_b", "u_tinorm"]].head()
```

## Power measurement (7.1)

Clause 7.1 asks for transformers and power transducer of class 0,5 or better, a range that
covers all instantaneous peaks (guide: -25 % to +125 % of rated power for megawatt-size active
control turbines) and a periodic check that the limits were never reached. `vm.powermeas`
documents all three and gives the power components for the budget.

```python
from ventometrics import powermeas as pm

pm.check_equipment(ct_class="0.2S", transducer_class=0.2, vt_class=0.2)
pm.check_range(range_min=-500, range_max=2500, p_rated=2000)

# 10 minute max and min of the power channel, not the means
p_max = rec["p"] + rng.uniform(20, 150, n)
p_min = rec["p"] - rng.uniform(20, 150, n)
rc = pm.range_exceedance(p_max, p_min, -500, 2500)
rc.ok, rc.n_exceeded, rc.headroom_max
```

Power components per bin (E.14 to E.16, E.5.5), here with the class 0,2S limits over the load
instead of the flat 0,75 % of E.14:

```python
p_bin = curve["p"].to_numpy()
u_ct = pm.u_current_transformers(p_bin, pm.ct_limit("0.2S", p_bin / 2000))
u_vt = pm.u_voltage_transformers(p_bin, 0.2)
u_pt = pm.u_power_transducer(2500, class_percent=0.2)
u_dp = pm.u_daq_power(3000)
```

These go into the budget as `u_P_CT`, `u_P_VT`, `u_P_PT` and `u_dP`. The limits of classes other
than 0,5 in `pm.CT_RATIO_ERROR` come from IEC 61869-2, which IEC 61400-12-1 does not quote; check
them against the standard.

## Rotor equivalent wind speed (9.1.3.2)

`ppm.check_rews_heights` checks the heights against 7.2.8 (at least three over the rotor, hub
height ± 1 %, one in the lower and one in the upper third). `ppm.rews_weights` gives the segment
weights `A_i / A` of Equations (6) to (8), `ppm.rotor_equivalent_wind_speed` the REWS of
Equation (5), with wind veer of Equation (Q.1).

```python
from ventometrics import ppm

heights = [116, 100, 80, 60, 40]  # Table 3 of the standard: H = 80 m, D = 100 m
ppm.check_rews_heights(heights, hub_height=80, diameter=100)["ok"]
w = ppm.rews_weights(heights, hub_height=80, diameter=100)
ppm.rotor_equivalent_wind_speed(np.array([[11.46, 10.43, 9.24, 7.81, 6.05]]), w)  # 9.38 m/s
```

## Complete uncertainty budget (Table D.1)

For a report the combination above is not enough: Table D.1 lists the components that shall be
in the analysis, and a zero needs a justification (E.14). `vm.budget.uncertainty_budget` goes
through all components of Table E.2 for every bin. Components that the set-up decides (no remote
sensing device, no REWS, no cold climate and so on) get their reason automatically. Every other
component needs a value or a reason in `not_applicable`; a forgotten one stops the function with
a list of what is missing. `Rel(x)` is a fraction of the bin wind speed or power.

```python
from ventometrics import budget as bd

values = {
    "u_P_CT": bd.Rel(0.0035 / np.sqrt(3)),  # class 0.2S, kW
    "u_P_VT": bd.Rel(0.0025 / np.sqrt(3)),
    "u_P_PT": 0.003 * 2000 / np.sqrt(3),
    "u_dP": 0.0,
    "u_VS_precal": u_cal,
    "u_VS_postcal": 0.0,
    "u_VS_class": u_class,
    "u_VS_mnt": bd.Rel(0.005),
    "u_VS_lgt": bd.Rel(0.001),  # top mounted with finial
    "u_dVS": 0.0,
    "u_VT_terrain": bd.Rel(0.02),
    "u_AD_method": u_ad,
    "u_T_cal": 0.1,
    "u_T_shield": 0.4,
    "u_T_mnt": 0.1,
    "u_dT": 0.0,
    "u_B_cal": 0.3,
    "u_B_mnt": 0.0,
    "u_dB": 0.0,
    "u_RH_cal": 3.0,
    "u_RH_mnt": 0.0,
    "u_dRH": 0.0,
    "u_M_shear": pc.method_uncertainty(f_shear, v),
    "u_M_veer": pc.method_uncertainty(f_veer, v),
    "u_M_sfx": bd.Rel(0.0),
    "u_M_tinorm": u_ti["u_tinorm"].reindex(curve.index).fillna(0).to_numpy(),
    "u_WV_cal": 1.0,
    "u_WV_nm": 1.0,
    "u_WV_bo": 0.5,
    "u_WV_oe": 0.0,
    "u_WV_mda": 0.0,
    "u_dWV": 0.0,
}
reasons = {"u_M_upflow": "flat terrain, upflow below 2 deg measured"}
cfg = bd.BudgetConfig(edition=2022, wind_speed="cup", site_calibration=False)
res = bd.uncertainty_budget(
    curve,
    values,
    c_v=c_v,
    c_t=air["c_t"],
    c_b=air["c_b"],
    c_rh=air["c_rh"],
    config=cfg,
    not_applicable=reasons,
)
res.table.query("bin == @curve.index[5]")[["symbol", "u", "c", "contribution", "status", "reason"]]
res.summary[["u_P", "u_V", "u_M", "u_M_tinorm", "type_a", "type_b", "combined"]].head()
```

A value of zero is fine where the component is part of the set-up but negligible (here the data
acquisition); `not_applicable` is for components that do not apply at all. Both appear in the
table.

Edition differences that the function takes care of:

- `u_M,Tinorm`: Ed. 3 adds it directly as a power (E.56, E.57). Ed. 2 has it in `u_M` (E.60),
  which is multiplied by `c_V`. Here it is divided by `c_V` first, so the contribution is the same.
- `s_sc`: Ed. 3 inside `u_VT` (E.45, after IEC 61400-12-3 COR1), so fully correlated in the AEP.
  Ed. 2 has it in `u_VT` (E.52) and again in (E.7); it is counted once, as category A of (E.7).
- Wind direction components are combined in `u_WD` (degrees) and reported, not in the power.

For the AEP build the budget again with the backward `c_V` and pass `bd.aep_inputs(res)` to
`pc.aep_uncertainty(..., correlation="components")` (E.58).

## Anemometer uncertainty and in-situ comparison (IEC 61400-50-1)

Calibration uncertainty from a wind tunnel certificate (expanded values, k = 2), interpolated
to any wind speed, and the drift between pre and post calibration:

```python
cert = an.certificate_uncertainty(
    v_ref=[4.07, 8.22, 12.17, 16.13], u_ref=[0.13, 0.11, 0.12, 0.15], u_dut=[0.68, 0.82, 0.95, 1.02], slope=0.04609
)
u_cal_at = an.interpolate_uncertainty(cert["v_ref"], cert["u_cal"], [4.0, 10.0, 16.0])
drift, at_speed = an.calibration_drift(pre=(0.04609, 0.276), post=(0.04619, 0.257))  # u_postcal
check = an.postcal_verdict(pre=(0.04609, 0.276), post=(0.04619, 0.257))  # PASSED / EXCEEDS LIMIT
```

After 11.3.3 the post calibration component is the largest difference between 4 and 12 m/s,
up to a maximum of 0.2 m/s, so `calibration_drift` cuts at 0.2 m/s by default.
`postcal_verdict` reports the uncut drift, so that a damaged sensor is not hidden behind the
capped value.

In-situ comparison of a primary and a control anemometer (clause 9): a transfer function from
period 1, applied to period 2 and evaluated per 1 m/s bin of the control anemometer.

```python
vc1 = rng.uniform(4, 12, 400)
vp1 = 1.018 * vc1 - 0.05 + rng.normal(0, 0.05, 400)
vc2 = rng.uniform(4, 12, 400)
vp2 = 1.018 * vc2 - 0.05 + rng.normal(0, 0.05, 400)
m, b, n_fit = an.insitu_regression(vc1, vp1)  # binning option 1, Eq. 23
result = an.insitu_evaluate(vc2, vp2, m * vc2 + b)  # gamma, sigma, delta per bin
an.insitu_verdict(result["delta"])  # PASSED / WITH PENALTY / FAILED
```

Binning option 2 (Eq. 24) uses `an.insitu_bin_table` and `an.insitu_predict_bins`.

## Site calibration (IEC 61400-12-3)

Correction factors are the mean ratio of the wind speed at the turbine position to the
reference mast, per 10° direction bin and per shear bin (Method 1). Without `alpha` the
factors are per direction only, as in Ed. 1.

```python
from ventometrics import sitecal

k = 5000
sc = pd.DataFrame({"v_ref": rng.uniform(4, 16, k), "wd": rng.uniform(80, 148, k), "alpha": rng.normal(0.1, 0.07, k)})
sc["v_tur"] = sc["v_ref"] * (1.0 + 0.002 * (sc["wd"] - 80) / 10 + 0.1 * (sc["alpha"] - 0.1))

factors, counts, cells = sitecal.correction_matrix(sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])  # n_min=3
complete = sitecal.completeness(sc["v_ref"], sc["wd"])  # criterion a per direction bin
check = sitecal.self_consistency(factors, sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])
u_coc = sitecal.change_in_correction(factors, sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])
v_turbine = sitecal.apply_correction(factors, sc["v_ref"], sc["wd"], sc["alpha"])
```

`sitecal.regression_by_direction` gives the regression method (slope and offset per
direction bin) instead.

**Quality checks.** The category A uncertainty comes from a k-fold cross validation
(10.1.1, Equations 5 to 7): the records are split by time into 10 folds, each fold is
predicted with the correction from the other nine. The convergence check (11.1) follows the
cumulative average of the self-consistency parameter per direction bin. Both expect the
records in time order.

```python
kf = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])
kf.s_sc, kf.folds[["n", "f", "d_std", "s"]]
conv = sitecal.convergence_check(factors, sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])
conv[["hours", "max_deviation", "converged"]]
curve = sitecal.cumulative_self_consistency(factors, sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])
```
