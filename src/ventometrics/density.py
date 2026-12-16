"""Air density, and temperature, pressure and density at other heights."""

from __future__ import annotations

import numpy as np

__all__ = [
    "air_density",
    "pressure_at_height",
    "temperature_at_height",
    "density_at_height",
    "R_DRY_AIR",
    "R_WATER_VAPOUR",
    "G",
    "LAPSE_RATE_STANDARD",
]

R_DRY_AIR = 287.05  # J/(kg K), IEC 61400-12-1
R_WATER_VAPOUR = 461.5  # J/(kg K)
G = 9.80665  # m/s²
LAPSE_RATE_STANDARD = -0.0065  # K/m, ICAO standard atmosphere


def air_density(temp_c, pressure_hpa, rel_humidity=0.0):
    """Air density in kg/m³ following IEC 61400-12-1.

    Args:
        temp_c: Air temperature in °C.
        pressure_hpa: Air pressure in hPa at the same height.
        rel_humidity: Relative humidity in % (0 to 100). Default 0 (dry air).

    The vapour pressure is approximated by ``P_w = 2.05e-5 * exp(0.0631846 * T)``
    with T in K, as in IEC 61400-12-1 Annex.

    Example:
        >>> round(float(air_density(15.0, 1013.25)), 4)
        1.225
    """
    t_k = temp_c + 273.15
    p_w = 2.05e-5 * np.exp(0.0631846 * t_k)
    phi = rel_humidity / 100.0
    return (1.0 / t_k) * (pressure_hpa * 100.0 / R_DRY_AIR - phi * p_w * (1.0 / R_DRY_AIR - 1.0 / R_WATER_VAPOUR))


def temperature_at_height(temp_c, from_height: float, to_height: float, lapse_rate: float = LAPSE_RATE_STANDARD):
    """Move air temperature to another height with a constant lapse rate.

    Args:
        temp_c: Temperature in °C at ``from_height``.
        from_height, to_height: Heights in m.
        lapse_rate: Temperature change per metre in K/m. Default -0.0065 (standard
            atmosphere). Use a measured gradient between two sensors where available.
    """
    return temp_c + lapse_rate * (to_height - from_height)


def pressure_at_height(pressure, temp_c, from_height: float, to_height: float, lapse_rate: float | None = None):
    """Move air pressure to another height with the barometric formula.

    Args:
        pressure: Pressure at ``from_height`` (returned in the same unit).
        temp_c: Temperature in °C at ``from_height``.
        from_height, to_height: Heights in m.
        lapse_rate: None (default) assumes an isothermal layer. A value in K/m (for example
            -0.0065) uses a linear temperature profile, as in the standard atmosphere.
    """
    t1 = temp_c + 273.15
    if lapse_rate is None or lapse_rate == 0:
        return pressure * np.exp(-G * (to_height - from_height) / (R_DRY_AIR * t1))
    t2 = t1 + lapse_rate * (to_height - from_height)
    return pressure * (t2 / t1) ** (-G / (R_DRY_AIR * lapse_rate))


def density_at_height(rho, temp_c, from_height: float, to_height: float, lapse_rate: float = LAPSE_RATE_STANDARD):
    """Move air density to another height (hydrostatic, linear temperature profile).

    With ``rho = p / (R * T)`` and the barometric formula follows
    ``rho2 / rho1 = (T2 / T1) ** (-g / (R * lapse_rate) - 1)``. With ``lapse_rate = 0`` the
    layer is isothermal and the density changes like the pressure.

    Args:
        rho: Air density in kg/m³ at ``from_height``.
        temp_c: Temperature in °C at ``from_height``.
        from_height, to_height: Heights in m, for example sensor height and hub height.
        lapse_rate: Temperature change per metre in K/m.
    """
    t1 = temp_c + 273.15
    if lapse_rate == 0:
        return rho * np.exp(-G * (to_height - from_height) / (R_DRY_AIR * t1))
    t2 = t1 + lapse_rate * (to_height - from_height)
    return rho * (t2 / t1) ** (-G / (R_DRY_AIR * lapse_rate) - 1.0)
