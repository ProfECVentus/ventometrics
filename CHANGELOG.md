# Changelog

Format after [Keep a Changelog](https://keepachangelog.com), versions after
[Semantic Versioning](https://semver.org).

## [Unreleased]

## [0.3.0] - 2026-12-30

### Added
- `clock`: logger clock jumps. `shift_from_difference` turns the clock difference stored by a
  logger into a time shift per record, `shift_clock` applies it and handles colliding
  timestamps, `shift_correlation` checks the result against a second logger or finds an unknown
  offset between two loggers.
- `filters.icing`: icing of cup anemometers from standstill, deviation of a pair and inverted
  shear, extended over the neighbouring suspicious records.
- `filters.constant_values` and `filters.spikes`: signals that do not change, single outliers.
- `timeseries.flag_periods`: list of the periods in which a flag is set.

## [0.2.0] - 2026-12-21

### Added
- `tinorm`: turbulence normalisation after IEC 61400-12-1 Annex M (2017 and 2022): initial and
  zero turbulence power curve (M.3), simulated 10 minute power (M.1), normalisation to a
  reference turbulence intensity (M.2), uncertainty with and without normalisation (E.11.4,
  M.5).
- `powermeas`: checks of the power measurement after IEC 61400-12-1, 7.1 (accuracy classes,
  full-scale range against the -25 % to +125 % guide, exceedance of the range limits from the
  10 minute max and min) and the power uncertainty components E.14 to E.16 and E.5.5, with
  current transformer limits over the load after IEC 61869-2.
- `ppm.check_rews_heights`: measurement heights against IEC 61400-12-1, 7.2.8. REWS docstrings
  with clause and equation references (9.1.3.2, Annex Q) and tests against Table 3 of the
  standard.
- `budget`: complete uncertainty budget after IEC 61400-12-1 Table D.1 and Table E.2 (2017 and
  2022). Every component per bin with category, symbol, unit, sensitivity, bin correlation,
  contribution, status and reason. Refuses to run while a component that applies has neither a
  value nor a reason (E.14). Combination after E.25 to E.57 (Ed. 3) and E.7 (Ed. 2),
  `aep_inputs` for `powercurve.aep_uncertainty` (E.58).
- `sitecal.kfold_uncertainty`: category A uncertainty of the site calibration by k-fold cross
  validation (IEC 61400-12-3:2022, 10.1.1, 10.1.2), for ratios, ratios per shear bin and
  regressions, optionally per direction bin.
- `sitecal.cumulative_self_consistency` and `sitecal.convergence_check` (IEC 61400-12-3:2022, 11.1).
- `sitecal.shear_exponent_pair(..., mounting=...)` refuses a top mounted anemometer.

## [0.1.0] - 2026-12-16

### Added
- First public version: modules `direction`, `distribution`, `shear`, `density`,
  `turbulence`, `timeseries`, `ppm`, `binning` and `synthetic`.
- Test suite with reference, property based (hypothesis), input type and doctests.
- `mcp`: long term correlation with OLS, orthogonal regression, variance ratio, speed ratio,
  speed sort and multiple regression, with averaging, minimum coverage, per sector and veer.
- `frequency_table` (speed x direction) and `weibull_by_sector`.
- `resample`: `min_coverage` and a dict of statistics per column. `momm`.
- `ti_by_sector`, `ti_month_hour`.
- `roughness_length`, `extrapolate_log`, `shear_by_sector`, `shear_by_time_of_day`.
- `sensors`: `sector_ratio`, `selective_average`, `in_shadow`.
- `corrections`: `recalibrate`, `apply_linear`, `offset_direction`, all for selectable periods.
- `in_sector`, `sector_statistics`, `basic_stats`.
- `offset_timestamps`, `merge_by_period`.
- `temperature_at_height`, `density_at_height`, lapse rate in `pressure_at_height`.
- `powercurve`: power performance after IEC 61400-12-1 (2005, 2017, 2022).
- `anemometer`: cup anemometer uncertainty and in-situ comparison (IEC 61400-50-1).
- `sitecal`: site calibration (IEC 61400-12-3, Annex C of IEC 61400-12-1 2005 and 2017).
- `site`: measurement sector and terrain assessment (IEC 61400-12-5).
- `filters`: serial filtering with record counts.
- Documentation website (MkDocs) with guides and the function reference, published on GitHub Pages.

### Changed
- Python 3.14 is tested in CI and listed as supported.
- `calibration_drift` caps the post calibration component at 0.2 m/s by default, as in
  IEC 61400-50-1:2022, 11.3.3 (`cap=None` gives the uncut value). New `postcal_verdict`
  reports the uncut drift and whether it exceeds 0.2 m/s.
- `sitecal.correction_matrix` uses `n_min=3` by default (criterion b of IEC 61400-12-3).
  Pass `n_min=1` to keep every cell with data.
- Docstrings and the power performance guide state that the shear exponent comes from side
  mounted anemometers of the same mounting type, never from the top mounted one.
- scipy is no longer a dependency. The Weibull fits use an own bisection (WAsP), a Newton
  iteration for the maximum likelihood equation (MLE) and `math.gamma`. scipy stays in the
  `dev` extra as the independent reference in the tests.
- `availability` counts the first and the last period against their full length, so a
  partly measured month shows its real coverage. It labels periods like `resample`.
- `combine_by_direction` moved to `sensors` (still importable from `timeseries`).
