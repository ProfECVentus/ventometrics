"""Turbulence normalisation of power curve data after IEC 61400-12-1 Annex M.

Annex M (informative) has the same content and numbering in Ed. 2 (2017) and Ed. 3 (2022):

- M.2: Equation (M.1) simulates the 10 minute mean power from the zero turbulence power curve
  and a Gaussian wind speed distribution, Equation (M.2) moves the measured power to a
  reference turbulence intensity.
- M.3: The zero turbulence power curve: initial curve from rated power, cut-in wind speed and
  maximum power coefficient, iterative adjustment of the three parameters, then the final
  curve from the data normalised to zero turbulence.
- M.5 and E.11.4: The uncertainty of the normalisation, or of the power curve without
  normalisation.

The reference turbulence intensity is 10 % unless defined otherwise (9.1.6, both editions).

Which wind speed and power to pass:

- Active power control: the air density normalised hub height wind speed and the measured
  power. The turbulence intensity stays the measured one (standard deviation over mean of the
  measured wind speed), the standard deviation used in (M.1) is that intensity times the
  normalised wind speed (M.2 a).
- Stall regulation: the measured hub height wind speed and the air density normalised power
  (M.2, last paragraph).

The bins are those of `ventometrics.powercurve`: 0.5 m/s, centred on multiples of 0.5 m/s, a bin
counts with at least 3 records.

Units: wind speed m/s, power kW, rotor area m², density kg/m³.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .powercurve import power_curve_bins

__all__ = [
    "ZeroTurbulenceCurve",
    "initial_zero_ti_curve",
    "simulate_10min_power",
    "zero_ti_power_curve",
    "normalise_turbulence",
    "u_tinorm",
    "u_ti_without_normalisation",
    "tinorm_uncertainty",
]

#: Highest wind speed of the zero turbulence curve, "far above cut-out (e.g. 100 m/s)" (M.3 d).
V_FAR = 100.0
#: Cut-in definition: lowest bin with at least 0.1 % of rated power (M.3 a, M.3 step 2).
CUT_IN_SHARE = 0.001

# Standard normal nodes for Equation (M.1). A plain grid instead of Gauss-Hermite, because the
# power curve has a step at cut-in and a corner at rated power. +-6 sigma, 0.02 sigma apart.
_Z = np.linspace(-6.0, 6.0, 601)
_W = np.exp(-0.5 * _Z**2)
_W /= _W.sum()


@dataclass(frozen=True)
class ZeroTurbulenceCurve:
    """Zero turbulence power curve with the parameters it was built from.

    Attributes:
        v: Wind speeds, ascending, ending at `V_FAR`.
        p: Power at ``v`` in kW. Zero below ``v[0]``.
        p_rated: Rated power of the adjusted initial curve, kW.
        v_cut_in: Cut-in wind speed of the adjusted initial curve, m/s.
        cp_max: Maximum power coefficient of the adjusted initial curve.
        iterations: Iterations of the M.3 adjustment.
        converged: Whether the three convergence criteria of M.3 were met.
        initial: The adjusted initial curve as ``(v, p)``.
    """

    v: np.ndarray
    p: np.ndarray
    p_rated: float
    v_cut_in: float
    cp_max: float
    iterations: int = 0
    converged: bool = True
    initial: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)


def _curve_arrays(curve) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(curve, ZeroTurbulenceCurve):
        return curve.v, curve.p
    v, p = curve
    return np.asarray(v, dtype=float), np.asarray(p, dtype=float)


def _cp(p_kw, v, rho, area):
    """Power coefficient ``P / (0.5 rho A v³)`` with P in kW."""
    v = np.asarray(v, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, np.asarray(p_kw, dtype=float) * 1000.0 / (0.5 * rho * area * v**3), np.nan)


def initial_zero_ti_curve(
    p_rated: float,
    v_cut_in: float,
    cp_max: float,
    area: float,
    rho_ref: float = 1.225,
    step: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Initial zero turbulence power curve (IEC 61400-12-1 M.3 a to d, Ed. 2 and Ed. 3).

    Zero below cut-in, constant ``cp_max`` (power rising with v³) up to the rated wind speed,
    rated power above it up to `V_FAR`. ``v_rated = (2 P_rated / (rho C_P,max A))^(1/3)``.

    Args:
        p_rated: Rated power, kW.
        v_cut_in: Cut-in wind speed, m/s.
        cp_max: Maximum power coefficient.
        area: Rotor swept area, m².
        rho_ref: Reference air density, kg/m³.
        step: Wind speed increment, at most 0.1 m/s (M.3 b).

    Returns:
        ``(v, p)`` with p in kW.

    Example:
        >>> v, p = initial_zero_ti_curve(2000.0, 3.0, 0.45, area=8000.0)
        >>> float(p[v.searchsorted(2.9)]), float(p[-1])
        (0.0, 2000.0)
    """
    if step > 0.1:
        raise ValueError("M.3 b requires increments of at most 0.1 m/s")
    v_rated = (2.0 * p_rated * 1000.0 / (rho_ref * cp_max * area)) ** (1.0 / 3.0)
    v = np.unique(np.concatenate((np.arange(0.0, v_rated + step, step), [v_cut_in, v_rated, V_FAR])))
    p = np.minimum(0.5 * rho_ref * cp_max * area * v**3 / 1000.0, p_rated)
    p[v < v_cut_in] = 0.0
    return v, p


def simulate_10min_power(curve, v, ti):
    """Simulated 10 minute mean power, IEC 61400-12-1 Equation (M.1) (Ed. 2 and Ed. 3).

    ``P_sim(v) = integral over v' >= 0 of P_I=0(v') f(v') dv'`` with a Gaussian ``f`` of mean ``v``
    and standard deviation ``ti * v`` (M.2 a and b). Wind speeds below zero contribute nothing,
    above the end of the curve the last power applies.

    Args:
        curve: `ZeroTurbulenceCurve` or ``(v, p)``.
        v: 10 minute mean wind speed (normalised for active power control), scalar or array.
        ti: Turbulence intensity, scalar or same shape as ``v``. 0 gives the curve itself.

    Returns:
        Simulated power in kW, same shape as ``v`` (a Series keeps the index of ``v``).

    Example:
        >>> curve = initial_zero_ti_curve(2000.0, 3.0, 0.45, area=8000.0)
        >>> p0 = simulate_10min_power(curve, 6.0, 0.0)
        >>> bool(simulate_10min_power(curve, 6.0, 0.15) > p0)  # ankle: turbulence adds power
        True
    """
    cv, cp = _curve_arrays(curve)
    index = v.index if isinstance(v, pd.Series) else None
    vv = np.asarray(v, dtype=float)
    tt = np.broadcast_to(np.asarray(ti, dtype=float), vv.shape)
    speeds = vv[..., None] + (tt * vv)[..., None] * _Z
    out = (np.interp(speeds, cv, cp, left=0.0, right=cp[-1]) * (speeds >= 0.0)) @ _W
    if index is not None:
        return pd.Series(out, index=index)
    return out if out.ndim else float(out)


def _bin_parameters(v_bin, p_bin, rho, area):
    """Maximum power, cut-in wind speed (lowest bin with >= 0.1 % of it) and maximum Cp."""
    p_max = float(np.nanmax(p_bin))
    above = np.flatnonzero(p_bin >= CUT_IN_SHARE * p_max)
    v_ci = float(v_bin[above[0]])
    cp_max = float(np.nanmax(_cp(p_bin, v_bin, rho, area)[p_bin > 0]))
    return p_max, v_ci, cp_max


def zero_ti_power_curve(
    v,
    p,
    ti,
    area: float,
    rho_ref: float = 1.225,
    width: float = 0.5,
    n_min: int = 3,
    max_iter: int = 20,
) -> ZeroTurbulenceCurve:
    """Zero turbulence power curve from 10 minute data, IEC 61400-12-1 M.3 (Ed. 2 and Ed. 3).

    1. Initial curve (`initial_zero_ti_curve`) from the measured bin-averaged curve: rated power
       = highest bin power, cut-in = lowest bin with at least 0.1 % of it, ``C_P,max`` = highest
       bin power coefficient.
    2. Simulate the bin-averaged curve with (M.1) at the bin-averaged turbulence intensity and
       adjust, in this order, rated power, cut-in wind speed and ``C_P,max`` until the
       simulated curve matches the measured one within 0.1 % (maximum power), 0.5 m/s
       (cut-in) and 0.01 (``C_P,max``).
    3. Normalise every record to zero turbulence with (M.2) and the adjusted initial curve,
       bin-average, extend the highest bin power to `V_FAR`.

    The standard says the parameters "shall be adjusted such that" the simulated values fit,
    without fixing the update rule. Used here: rated power and ``C_P,max`` scaled by the ratio
    measured / simulated, the cut-in wind speed shifted by the difference.

    Args:
        v: Hub height wind speed per record (air density normalised for active power control).
        p: Power per record, kW (air density normalised for stall regulation). Use the data
            that is not yet shear corrected or normalised (M.3, first paragraph).
        ti: Measured turbulence intensity per record.
        area: Rotor swept area, m².
        rho_ref: Reference air density, kg/m³.
        width: Bin width, m/s.
        n_min: Records per complete bin. Only complete bins are used.
        max_iter: Upper limit for the adjustment loop.

    Returns:
        `ZeroTurbulenceCurve`. ``converged`` is False if the loop hit ``max_iter``.
    """
    bins = power_curve_bins(v, p, extra={"ti": ti}, width=width, n_min=n_min)
    bins = bins[bins["complete"]]
    if len(bins) < 3:
        raise ValueError("need at least three complete bins for the zero turbulence curve")
    vb, pb, tb = (bins[c].to_numpy() for c in ("v", "p", "ti"))
    p_meas, vci_meas, cp_meas = _bin_parameters(vb, pb, rho_ref, area)

    p_rated, v_ci, cp_max = p_meas, vci_meas, cp_meas

    def simulate():
        curve = initial_zero_ti_curve(p_rated, v_ci, cp_max, area, rho_ref)
        return curve, _bin_parameters(vb, simulate_10min_power(curve, vb, tb), rho_ref, area)

    converged = False
    iterations = 0
    while not converged and iterations < max_iter:
        iterations += 1
        _, (p_sim, _, _) = simulate()
        p_rated *= p_meas / p_sim
        _, (_, vci_sim, _) = simulate()
        v_ci = max(v_ci + vci_meas - vci_sim, 0.0)
        _, (_, _, cp_sim) = simulate()
        cp_max *= cp_meas / cp_sim
        initial, (p_sim, vci_sim, cp_sim) = simulate()
        converged = (
            abs(p_sim / p_meas - 1.0) <= 0.001 and abs(vci_sim - vci_meas) <= 0.5 and abs(cp_sim - cp_meas) <= 0.01
        )

    vv = np.asarray(v, dtype=float)
    pp = np.asarray(p, dtype=float)
    p0 = pp - simulate_10min_power(initial, vv, np.asarray(ti, dtype=float)) + simulate_10min_power(initial, vv, 0.0)
    final = power_curve_bins(vv, p0, width=width, n_min=n_min)
    final = final[final["complete"]]
    cv = np.append(final["v"].to_numpy(), V_FAR)
    cp = np.append(final["p"].to_numpy(), final["p"].iloc[-1])
    return ZeroTurbulenceCurve(cv, cp, p_rated, v_ci, cp_max, iterations, converged, initial)


def _reference_ti(ti_ref, v):
    if callable(ti_ref):
        return np.asarray(ti_ref(np.asarray(v, dtype=float)), dtype=float)
    return np.asarray(ti_ref, dtype=float)


def normalise_turbulence(
    v,
    p,
    ti,
    ti_ref: float | Callable | np.ndarray = 0.10,
    *,
    curve: ZeroTurbulenceCurve | None = None,
    area: float | None = None,
    rho_ref: float = 1.225,
):
    """Power normalised to a reference turbulence intensity, Equation (M.2) (Ed. 2 and Ed. 3).

    ``P_Iref = P - P_sim(v, I_measured) + P_sim(v, I_ref)``, both simulated with (M.1).

    Args:
        v: Hub height wind speed per record (air density normalised for active power control).
        p: Power per record, kW (air density normalised for stall regulation).
        ti: Measured turbulence intensity per record.
        ti_ref: Reference turbulence intensity: a number (default 0.10 after 9.1.6), an array per
            record, or a function of the wind speed.
        curve: Zero turbulence curve. If None it is built with `zero_ti_power_curve`, which
            needs ``area``.
        area: Rotor swept area, m², only needed without ``curve``.
        rho_ref: Reference air density, kg/m³, only needed without ``curve``.

    Returns:
        Normalised power, same type as ``p`` (a Series keeps its index).
    """
    if curve is None:
        if area is None:
            raise ValueError("pass either curve or area")
        curve = zero_ti_power_curve(v, p, ti, area, rho_ref)
    vv = np.asarray(v, dtype=float)
    tt = np.asarray(ti, dtype=float)
    out = (
        np.asarray(p, dtype=float)
        - simulate_10min_power(curve, vv, tt)
        + simulate_10min_power(curve, vv, _reference_ti(ti_ref, vv))
    )
    return pd.Series(out, index=p.index) if isinstance(p, pd.Series) else out


def u_tinorm(p_normalised, p_measured):
    """Standard uncertainty of the turbulence normalisation per bin, ``|ΔP| / sqrt(3)``.

    IEC 61400-12-1 E.11.4 a) and b), same in M.5 a) and b): the deviation between the bin-averaged
    power curve with and without normalisation is the maximum uncertainty, rectangular
    distribution. Symbol ``u_M,tinorm,i``, kW.

    How it enters the bin uncertainty differs between the editions:

    - Ed. 2 (2017): part of the method uncertainty ``u_M,i`` (E.60), which (E.7) multiplies by
      the wind speed sensitivity ``c_V,i``. The component itself is a power. The standard does not
      say how to convert it; dividing by ``c_V,i`` before it goes into ``u_M,i`` gives the same
      contribution as Ed. 3.
    - Ed. 3 (2022): no longer in ``u_M,i`` (E.53). (E.7) and (E.8) add ``u_M,Tinorm,i`` directly as
      a power.

    Example:
        >>> u_tinorm([1000.0, 1500.0], [1010.0, 1491.0]).round(2).tolist()
        [5.77, 5.2]
    """
    return np.abs(np.asarray(p_normalised, dtype=float) - np.asarray(p_measured, dtype=float)) / np.sqrt(3.0)


def u_ti_without_normalisation(p_low, p_high):
    """Uncertainty from turbulence effects without normalisation, ``|ΔP| * 2 / sqrt(3)`` per bin.

    IEC 61400-12-1 M.5 steps 1) and 2) (Ed. 2 and Ed. 3), referred to by E.11.4: normalise the
    curve once to a very low and once to a very high turbulence intensity (0.05 and 0.15 unless
    defined otherwise). The deviation is half the maximum uncertainty, rectangular
    distribution. For a comparison with a warranted curve, use the measured and the warranted
    turbulence intensity instead (M.5 step 3). kW.

    Example:
        >>> u_ti_without_normalisation([990.0], [1010.0]).round(2).tolist()
        [23.09]
    """
    return np.abs(np.asarray(p_high, dtype=float) - np.asarray(p_low, dtype=float)) * 2.0 / np.sqrt(3.0)


def tinorm_uncertainty(
    v,
    p,
    ti,
    area: float,
    *,
    normalised: bool = True,
    ti_ref: float | Callable | np.ndarray = 0.10,
    ti_low: float | Callable | np.ndarray = 0.05,
    ti_high: float | Callable | np.ndarray = 0.15,
    rho_ref: float = 1.225,
    curve: ZeroTurbulenceCurve | None = None,
    width: float = 0.5,
    n_min: int = 3,
) -> pd.DataFrame:
    """Turbulence uncertainty per bin in one call, IEC 61400-12-1 E.11.4 and M.5 (Ed. 2 and Ed. 3).

    Args:
        v, p, ti: As in `normalise_turbulence`.
        area: Rotor swept area, m².
        normalised: True if the reported curve is turbulence normalised (`u_tinorm`), False
            if not (`u_ti_without_normalisation` with ``ti_low`` and ``ti_high``).
        ti_ref: Reference turbulence intensity of the reported curve.
        ti_low, ti_high: Extreme turbulence intensities for the case without normalisation.
        rho_ref: Reference air density, kg/m³.
        curve: Zero turbulence curve, built from the data if None.
        width, n_min: Binning as in `ventometrics.powercurve.power_curve_bins`.

    Returns:
        DataFrame indexed by bin number with ``bin_centre``, ``n``, ``v``, the two compared
        bin powers ``p_a`` and ``p_b``, and ``u_tinorm`` in kW. The bin wind speed is that of
        the measured data in both cases, so the rows line up with the power curve bins.
    """
    if curve is None:
        curve = zero_ti_power_curve(v, p, ti, area, rho_ref, width, n_min)
    if normalised:
        p_a = normalise_turbulence(v, p, ti, ti_ref, curve=curve)
        p_b = np.asarray(p, dtype=float)
        rule = u_tinorm
    else:
        p_a = normalise_turbulence(v, p, ti, ti_low, curve=curve)
        p_b = normalise_turbulence(v, p, ti, ti_high, curve=curve)
        rule = u_ti_without_normalisation
    bins = power_curve_bins(v, p_a, extra={"p_b": p_b}, width=width, n_min=n_min)
    out = bins[["bin_centre", "n", "v", "p", "p_b"]].rename(columns={"p": "p_a"})
    out["u_tinorm"] = rule(out["p_a"], out["p_b"])
    return out
