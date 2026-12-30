"""ventometrics: statistics for wind measurement time series.

A compendium of functions that work directly on pandas Series, DataFrames and numpy
arrays. No own data container: bring your data as it is.

Modules:
    direction: Vector mean, Yamartino standard deviation, sectors, veer, statistics per sector.
    distribution: Weibull fits, histograms, speed x direction frequency table, Weibull per sector.
    shear: Power law and log law, overall, per sector and per time of day, extrapolation.
    density: Air density (IEC 61400-12-1), temperature, pressure and density at other heights.
    turbulence: Turbulence intensity per speed bin, per sector and as 12 x 24 table.
    timeseries: Resampling with minimum coverage, availability, mean of monthly means,
        profiles, gaps, time shifts, merging of data sets.
    sensors: Sector ratio (mast shadow), selective average of two anemometers.
    clock: Logger clock jumps: shift from the stored difference, correction, check against a
        second logger.
    corrections: Recalibration, linear corrections, direction offsets, for selected periods.
    mcp: Long term correlation (OLS, orthogonal, variance ratio, speed ratio, speed sort,
        multiple regression), per sector.
    summary: Overview statistics per column.
    powercurve: Power performance after IEC 61400-12-1 (2005, 2017, 2022): bins, database,
        AEP, sensitivity coefficients, uncertainty incl. shear and veer method terms.
    budget: Complete uncertainty budget per bin and component (IEC 61400-12-1 Table D.1,
        Table E.2), with reasons for components that do not apply.
    powermeas: Power measurement equipment, range and exceedance checks (IEC 61400-12-1, 7.1),
        power uncertainty components (E.14 to E.16, E.5.5).
    tinorm: Turbulence normalisation of power curve data and its uncertainty
        (IEC 61400-12-1 Annex M, E.11.4).
    anemometer: Cup anemometer uncertainty and in-situ comparison (IEC 61400-50-1).
    sitecal: Site calibration (IEC 61400-12-3, Annex C of IEC 61400-12-1 2005 / 2017).
    site: Measurement sector from turbines and obstacles, terrain assessment (IEC 61400-12-5).
    filters: Serial filtering with record counts per step, icing, constant values, spikes.
    ppm: Rotor equivalent wind speed, density normalisation, method of bins.
    binning: Bin indices and edges.
    synthetic: Synthetic wind speed and direction series.
"""

from importlib.metadata import PackageNotFoundError, version

from . import (
    anemometer,
    binning,
    budget,
    clock,
    corrections,
    density,
    direction,
    distribution,
    filters,
    mcp,
    powercurve,
    powermeas,
    ppm,
    sensors,
    shear,
    site,
    sitecal,
    summary,
    synthetic,
    timeseries,
    tinorm,
    turbulence,
)
from .corrections import apply_linear, offset_direction, recalibrate
from .density import air_density, density_at_height, pressure_at_height, temperature_at_height
from .direction import (
    direction_difference,
    in_sector,
    mean_direction,
    sector_index,
    sector_statistics,
    std_direction,
    wind_components,
)
from .distribution import WeibullFit, frequency_table, power_density, speed_histogram, weibull_by_sector, weibull_fit
from .sensors import sector_ratio, selective_average
from .shear import (
    extrapolate,
    extrapolate_log,
    roughness_length,
    shear_by_sector,
    shear_by_time_of_day,
    shear_exponent,
)
from .summary import basic_stats
from .timeseries import (
    availability,
    diurnal_profile,
    find_gaps,
    flag_periods,
    merge_by_period,
    momm,
    month_hour_table,
    offset_timestamps,
    resample,
)
from .turbulence import ti_by_sector, ti_by_speed_bin, ti_month_hour, turbulence_intensity

try:
    __version__ = version("ventometrics")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0"

__all__ = [
    "sitecal",
    "site",
    "powercurve",
    "powermeas",
    "filters",
    "anemometer",
    "binning",
    "budget",
    "clock",
    "corrections",
    "density",
    "direction",
    "distribution",
    "mcp",
    "ppm",
    "sensors",
    "shear",
    "summary",
    "synthetic",
    "timeseries",
    "tinorm",
    "turbulence",
    "WeibullFit",
    "air_density",
    "apply_linear",
    "availability",
    "basic_stats",
    "density_at_height",
    "direction_difference",
    "diurnal_profile",
    "extrapolate",
    "extrapolate_log",
    "find_gaps",
    "flag_periods",
    "frequency_table",
    "in_sector",
    "mean_direction",
    "merge_by_period",
    "momm",
    "month_hour_table",
    "offset_direction",
    "offset_timestamps",
    "power_density",
    "pressure_at_height",
    "recalibrate",
    "resample",
    "roughness_length",
    "sector_index",
    "sector_ratio",
    "sector_statistics",
    "selective_average",
    "shear_by_sector",
    "shear_by_time_of_day",
    "shear_exponent",
    "speed_histogram",
    "std_direction",
    "temperature_at_height",
    "ti_by_sector",
    "ti_by_speed_bin",
    "ti_month_hour",
    "turbulence_intensity",
    "weibull_by_sector",
    "weibull_fit",
    "wind_components",
]
