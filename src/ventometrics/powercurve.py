"""Power performance after IEC 61400-12-1 (Ed. 1 2005, Ed. 2 2017, Ed. 3 2022).

The computational core is the same in all three editions:

- Bins of 0.5 m/s centred on multiples of 0.5 m/s, bin 1 = [0.25, 0.75).
- A bin is complete with at least 30 minutes of data (3 records of 10 minutes).
- Air density from pressure and temperature (Ed. 2 and 3 add humidity, Ed. 1 uses dry air:
  ``rel_humidity=0``), normalisation of the wind speed (active power control) or of the
  power (stall regulation) to a reference density.
- AEP with a Rayleigh distribution, measured and extrapolated, "incomplete" below 95 %.
- Uncertainty: category A from the scatter of the power per bin, category B from components
  times sensitivity coefficients.

Where the editions differ, the functions have an argument for it (for example the
correlation model of the AEP uncertainty). The shear and veer method uncertainty of
Annex E (Ed. 2 and 3) is in `shear_factor` and `veer_factor`.

Units: wind speed m/s, power kW, temperature °C (or K where stated), pressure hPa,
relative humidity %, density kg/m³.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .density import R_DRY_AIR, R_WATER_VAPOUR
from .ppm import rews_weights

__all__ = [
    "bin_number",
    "normalise_power",
    "power_curve_bins",
    "reported_bins",
    "database_check",
    "rayleigh_cdf",
    "bin_probabilities",
    "aep_measured",
    "aep_extrapolated",
    "aep_table",
    "sensitivity_wind_speed",
    "density_derivatives",
    "sensitivity_air",
    "combine_bin_uncertainty",
    "aep_uncertainty",
    "rotor_slices",
    "shear_factor",
    "veer_factor",
    "method_uncertainty",
    "u_air_density_method",
]

HOURS_PER_YEAR = 8760.0


# ---- binning and database --------------------------------------------------------------


def bin_number(v, width: float = 0.5):
    """IEC bin number: bins centred on multiples of ``width``, bin 1 = [width/2, 3 width/2).

    ``bin = floor((v - width/2) / width) + 1``. Speeds below ``width/2`` give 0 or less.

    Example:
        >>> bin_number([0.25, 0.74, 0.75, 8.1]).tolist()
        [1, 1, 2, 16]
    """
    v = np.asarray(v, dtype=float)
    return (np.floor((v - width / 2.0) / width) + 1).astype(int)


def normalise_power(power, rho, rho_ref: float):
    """Power normalised to a reference density for stall regulated turbines, ``P * rho_ref / rho``."""
    return power * rho_ref / rho


def power_curve_bins(
    speed,
    power,
    extra: Mapping | pd.DataFrame | None = None,
    width: float = 0.5,
    n_min: int = 3,
) -> pd.DataFrame:
    """Method of bins with everything Annex E needs per bin.

    Args:
        speed: Normalised wind speed per record (the power curve wind speed).
        power: Power per record (normalised for stall regulation), kW.
        extra: Further series per record whose bin means are needed later, for example
            ``{"v_meas": ..., "temp_c": ..., "pressure": ..., "rh": ..., "rho": ..., "alpha": ...}``.
        width: Bin width in m/s.
        n_min: Records a complete bin needs (3 = 30 minutes of 10 minute data).

    Returns:
        DataFrame indexed by the bin number with ``bin_centre``, ``n``, ``v`` (Eq. 15),
        ``p`` (Eq. 16), ``sigma_p`` (E.9, N-1), ``s_p`` (E.10, category A), ``complete`` and the
        bin means of ``extra``. Only bins with data are listed.
    """
    df = pd.DataFrame({"v": np.asarray(speed, dtype=float), "p": np.asarray(power, dtype=float)})
    if extra is not None:
        for name, values in dict(extra).items():
            df[name] = np.asarray(values, dtype=float)
    df = df.dropna(subset=["v", "p"])
    df["bin"] = bin_number(df["v"].to_numpy(), width)
    df = df[df["bin"] >= 1]
    g = df.groupby("bin")
    out = g.mean()
    out.insert(0, "n", g.size())
    out["sigma_p"] = g["p"].std()
    out["s_p"] = out["sigma_p"] / np.sqrt(out["n"])
    out["complete"] = out["n"] >= n_min
    out.insert(0, "bin_centre", out.index * width)
    return out


def reported_bins(bins: pd.DataFrame) -> pd.DataFrame:
    """The bins to report: from the first complete bin up to (not including) the first incomplete
    or empty bin above it.

    Empty bins below the first complete bin (no production at very low speeds) are skipped.
    """
    if not bins["complete"].any():
        return bins.iloc[0:0]
    full = bins["complete"].reindex(range(1, int(bins.index.max()) + 2), fill_value=False)
    first = int(full.idxmax())
    after = full.loc[first:]
    last = int(after[~after].index.min()) - 1
    return bins.loc[first:last]


def database_check(
    bins: pd.DataFrame,
    rated_power: float,
    cut_in: float,
    n_records: int | None = None,
    record_minutes: float = 10.0,
    min_hours: float = 180.0,
) -> dict:
    """Database requirements of IEC 61400-12-1 (clause 8.5): range and duration.

    The reported range must reach from 1 m/s below cut in to 1.5 times the wind speed at
    85 % of rated power, and the database must hold at least ``min_hours`` hours.

    Args:
        bins: Result of `power_curve_bins`.
        rated_power: Rated power in kW.
        cut_in: Cut in wind speed in m/s.
        n_records: Number of valid records. Default: the sum of ``n`` over all bins.

    Returns:
        Dict with ``v_85``, ``v_needed_low``, ``v_needed_high``, ``v_reported_low``,
        ``v_reported_high``, ``hours`` and the flags ``range_ok``, ``hours_ok`` and ``ok``.
    """
    rep = reported_bins(bins)
    n_total = int(bins["n"].sum()) if n_records is None else int(n_records)
    rising = rep[rep["p"] <= rep["p"].cummax()]
    v_85 = float(np.interp(0.85 * rated_power, rising["p"], rising["v"])) if len(rising) else np.nan
    hours = n_total * record_minutes / 60.0
    lo = float(rep["bin_centre"].min()) if len(rep) else np.nan
    hi = float(rep["bin_centre"].max()) if len(rep) else np.nan
    width = float(bins["bin_centre"].iloc[0] / bins.index[0])
    range_ok = bool(len(rep)) and lo <= cut_in - 1.0 + width / 2 and hi >= 1.5 * v_85 - width / 2
    return {
        "v_85": v_85,
        "v_needed_low": cut_in - 1.0,
        "v_needed_high": 1.5 * v_85,
        "v_reported_low": lo,
        "v_reported_high": hi,
        "hours": hours,
        "range_ok": range_ok,
        "hours_ok": hours >= min_hours,
        "ok": range_ok and hours >= min_hours,
    }


# ---- AEP ---------------------------------------------------------------------------------


def rayleigh_cdf(v, v_ave: float):
    """Rayleigh cumulative distribution ``1 - exp(-pi/4 (v / v_ave)^2)`` (Eq. 18 in Ed. 3)."""
    return 1.0 - np.exp(-np.pi / 4.0 * (np.asarray(v, dtype=float) / v_ave) ** 2)


def bin_probabilities(v, v_ave: float, start_offset: float = 0.5) -> np.ndarray:
    """``f_i = F(V_i) - F(V_i-1)`` with the AEP convention ``V_0 = V_1 - start_offset``."""
    v = np.asarray(v, dtype=float)
    previous = np.r_[v[0] - start_offset, v[:-1]]
    return rayleigh_cdf(v, v_ave) - rayleigh_cdf(previous, v_ave)


def aep_measured(v, p, v_ave: float, hours: float = HOURS_PER_YEAR) -> float:
    """AEP-measured (Eq. 17 in Ed. 3, Eq. 9 in Ed. 1): trapezoid sum over the complete bins.

    The sum starts at ``V_1 - 0.5`` m/s with 0 kW, above the last bin the power is 0.
    ``v`` and ``p`` are the bin values of the reported (complete) bins, result in kWh.
    """
    v = np.asarray(v, dtype=float)
    p = np.asarray(p, dtype=float)
    previous_p = np.r_[0.0, p[:-1]]
    return float(hours * np.sum(bin_probabilities(v, v_ave) * (previous_p + p) / 2.0))


def aep_extrapolated(v, p, v_ave: float, cut_out: float, p_const: float | None = None, hours: float = HOURS_PER_YEAR):
    """AEP-extrapolated: AEP-measured plus constant power from the last complete bin to cut out.

    ``p_const`` defaults to the power of the last complete bin (clause 9.3 in Ed. 3).
    """
    p = np.asarray(p, dtype=float)
    p_last = p[-1] if p_const is None else p_const
    tail = rayleigh_cdf(cut_out, v_ave) - rayleigh_cdf(np.asarray(v, dtype=float)[-1], v_ave)
    return aep_measured(v, p, v_ave, hours) + float(hours * tail * p_last)


def aep_table(v, p, cut_out: float, v_aves=(4, 5, 6, 7, 8, 9, 10, 11), hours: float = HOURS_PER_YEAR) -> pd.DataFrame:
    """AEP-measured, AEP-extrapolated and completeness for several annual mean wind speeds.

    AEP-measured is "incomplete" when it is less than 95 % of AEP-extrapolated.
    """
    rows = []
    for a in v_aves:
        m = aep_measured(v, p, a, hours)
        e = aep_extrapolated(v, p, a, cut_out, hours=hours)
        rows.append({"aep_measured": m, "aep_extrapolated": e, "ratio": m / e, "complete": m / e >= 0.95})
    return pd.DataFrame(rows, index=pd.Index(list(v_aves), name="v_ave"))


# ---- sensitivity coefficients ----------------------------------------------------------


def sensitivity_wind_speed(v, p, scheme: str = "central") -> np.ndarray:
    """Sensitivity of the power to the wind speed per bin, ``c_V`` in kW/(m/s).

    Args:
        v, p: Bin wind speed and power of the reported bins.
        scheme: ``"central"`` for the power curve uncertainty (mean of both slopes, forward
            difference in the first and backward difference in the last bin, Table E.2 of
            Ed. 3). ``"backward"`` for the AEP uncertainty, starting with ``V_1 - 0.5`` m/s and
            0 kW like the AEP sum.
    """
    v = np.asarray(v, dtype=float)
    p = np.asarray(p, dtype=float)
    if scheme == "backward":
        return (p - np.r_[0.0, p[:-1]]) / (v - np.r_[v[0] - 0.5, v[:-1]])
    if scheme != "central":
        raise ValueError("scheme must be 'central' or 'backward'")
    slope = np.diff(p) / np.diff(v)
    if slope.size == 0:
        return np.full(v.shape, np.nan)
    return np.r_[slope[0], (slope[:-1] + slope[1:]) / 2.0, slope[-1]]


def density_derivatives(temp_c, pressure_hpa, rel_humidity=0.0) -> dict:
    """Partial derivatives of the IEC air density with respect to T, B and RH.

    Returns a dict with ``rho`` (kg/m³), ``d_temp`` (kg/m³ per K), ``d_pressure`` (per hPa) and
    ``d_rh`` (per % RH), from ``rho = (B / R0 - phi * Pw * (1/R0 - 1/Rw)) / T`` with
    ``Pw = 2.05e-5 * exp(0.0631846 T)``.
    """
    t = np.asarray(temp_c, dtype=float) + 273.15
    phi = np.asarray(rel_humidity, dtype=float) / 100.0
    pw = 2.05e-5 * np.exp(0.0631846 * t)
    k = 1.0 / R_DRY_AIR - 1.0 / R_WATER_VAPOUR
    rho = (np.asarray(pressure_hpa, dtype=float) * 100.0 / R_DRY_AIR - phi * pw * k) / t
    return {
        "rho": rho,
        "d_temp": -rho / t - phi * k * 0.0631846 * pw / t,
        "d_pressure": 100.0 / (R_DRY_AIR * t),
        "d_rh": -pw * k / t / 100.0,
    }


def sensitivity_air(c_v, v, temp_c, pressure_hpa, rel_humidity=0.0, power=None, regulation: str = "active"):
    """Sensitivities of the normalised power to temperature, pressure and humidity per bin.

    Active power control (wind speed normalised): ``c_X = c_V * v / (3 rho) * d rho / dX``
    (E.17, E.19, E.21 of Ed. 3). Stall regulation (power normalised): ``c_X = -P / rho * d rho / dX``.

    Returns:
        DataFrame with ``c_t`` (kW/K), ``c_b`` (kW/hPa) and ``c_rh`` (kW/%RH), signed.
    """
    d = density_derivatives(temp_c, pressure_hpa, rel_humidity)
    if regulation == "active":
        factor = np.asarray(c_v, dtype=float) * np.asarray(v, dtype=float) / (3.0 * d["rho"])
    elif regulation == "stall":
        if power is None:
            raise ValueError("stall regulation needs the bin power")
        factor = -np.asarray(power, dtype=float) / d["rho"]
    else:
        raise ValueError("regulation must be 'active' or 'stall'")
    return pd.DataFrame({"c_t": factor * d["d_temp"], "c_b": factor * d["d_pressure"], "c_rh": factor * d["d_rh"]})


# ---- uncertainty -----------------------------------------------------------------------


def _components(components: Mapping, n: int) -> dict:
    out = {}
    for name, item in components.items():
        if isinstance(item, tuple):
            c, u = item
        else:
            c, u = 1.0, item
        out[name] = (
            np.broadcast_to(np.asarray(c, dtype=float), (n,)),
            np.broadcast_to(np.asarray(u, dtype=float), (n,)),
        )
    return out


def combine_bin_uncertainty(type_a, components: Mapping) -> pd.DataFrame:
    """Category A, category B and combined standard uncertainty of the power per bin.

    Args:
        type_a: ``s_P`` per bin (kW).
        components: ``{name: (sensitivity, uncertainty)}`` or ``{name: uncertainty}`` for
            components already in kW. Sensitivities and uncertainties are scalars or arrays per
            bin, for example ``{"u_p": u_p, "u_v": (c_v, u_v), "u_t": (c_t, u_t)}``.

    Returns:
        DataFrame with one column per component (in kW), ``type_a``, ``type_b`` and ``combined``.
    """
    a = np.asarray(type_a, dtype=float)
    parts = {name: c * u for name, (c, u) in _components(components, a.size).items()}
    out = pd.DataFrame({name: np.abs(val) for name, val in parts.items()})
    out["type_a"] = a
    out["type_b"] = np.sqrt(sum(val**2 for val in parts.values())) if parts else np.zeros(a.size)
    out["combined"] = np.hypot(out["type_a"], out["type_b"])
    return out


def aep_uncertainty(
    v,
    v_ave: float,
    type_a,
    components: Mapping,
    correlation: str = "components",
    hours: float = HOURS_PER_YEAR,
) -> dict:
    """Standard uncertainty of AEP-measured.

    Args:
        v: Bin wind speeds of the reported bins.
        v_ave: Annual mean wind speed of the Rayleigh distribution.
        type_a: ``s_P`` per bin (kW).
        components: As in `combine_bin_uncertainty`, with sensitivities for the AEP
            (for ``c_V`` use ``scheme="backward"``).
        correlation: ``"components"`` (Ed. 2 and 3, Eq. E.58): every category B component is
            fully correlated between bins, components are independent of each other.
            ``"full"`` (Ed. 1): the category B components are combined per bin first and the
            combined value is treated as fully correlated between bins.

    Returns:
        Dict with ``total``, ``type_a`` and ``components`` (contribution of each category B
        component in kWh, for ``"components"`` only), all in kWh.
    """
    f = bin_probabilities(v, v_ave)
    a = np.asarray(type_a, dtype=float)
    comps = _components(components, f.size)
    a_sum = np.sum(f**2 * a**2)
    if correlation == "components":
        parts = {name: np.sum(f * c * u) for name, (c, u) in comps.items()}
        total = hours * np.sqrt(a_sum + sum(p**2 for p in parts.values()))
        return {
            "total": float(total),
            "type_a": float(hours * np.sqrt(a_sum)),
            "components": {k: float(hours * abs(p)) for k, p in parts.items()},
        }
    if correlation == "full":
        u_b = np.sqrt(sum((c * u) ** 2 for c, u in comps.values())) if comps else np.zeros(f.size)
        total = hours * np.sqrt(a_sum + np.sum(f * u_b) ** 2)
        return {"total": float(total), "type_a": float(hours * np.sqrt(a_sum)), "components": {}}
    raise ValueError("correlation must be 'components' or 'full'")


def rotor_slices(hub_height: float, diameter: float, n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """``n`` virtual heights at the centres of equal height slices of the rotor, and their area weights.

    Used for the shear and veer method uncertainty (E.11.2 of Ed. 3).
    """
    z = hub_height - diameter / 2.0 + (np.arange(n) + 0.5) * diameter / n
    return z, rews_weights(z, hub_height, diameter)


def shear_factor(alpha, hub_height: float, diameter: float, alpha_upper=None, n: int = 20):
    """Rotor equivalent speed ratio ``f_r = (sum (v_k / v_h)^3 A_k / A)^(1/3)`` for a power law profile.

    Below hub height the exponent ``alpha``, above it ``alpha_upper`` (default ``alpha / 2``,
    E.11.2.2.2 of Ed. 3). ``alpha`` may be an array (one value per bin).
    """
    z, w = rotor_slices(hub_height, diameter, n)
    a = np.atleast_1d(np.asarray(alpha, dtype=float))[:, None]
    au = a / 2.0 if alpha_upper is None else np.atleast_1d(np.asarray(alpha_upper, dtype=float))[:, None]
    ratio = np.where(z < hub_height, (z / hub_height) ** a, (z / hub_height) ** au)
    result = (ratio**3 @ w) ** (1.0 / 3.0)
    return float(result[0]) if np.ndim(alpha) == 0 else result


def veer_factor(veer_per_100m: float, hub_height: float, diameter: float, n: int = 20) -> float:
    """Rotor equivalent speed ratio for linear veer relative to hub height (E.11.2.3.2 of Ed. 3)."""
    z, w = rotor_slices(hub_height, diameter, n)
    phi = np.radians(veer_per_100m * (z - hub_height) / 100.0)
    return float(np.sum(np.cos(phi) ** 3 * w) ** (1.0 / 3.0))


def method_uncertainty(factor, v):
    """Method uncertainty from a rotor equivalent factor, ``|f - 1| / sqrt(3) * v`` (E.23, E.24)."""
    return np.abs(np.asarray(factor, dtype=float) - 1.0) / np.sqrt(3.0) * v


def u_air_density_method(v_measured, v_normalised):
    """Air density normalisation method uncertainty per bin, ``|V_meas - V_n| / 2`` (E.10.15 of Ed. 3)."""
    return np.abs(np.asarray(v_measured, dtype=float) - np.asarray(v_normalised, dtype=float)) / 2.0
