"""Electric power measurement after IEC 61400-12-1, 7.1, and its uncertainty (E.5).

Clause 7.1 (same wording in Ed. 2 2017 and Ed. 3 2022) asks for:

- Current transformers after IEC 61869-2 and voltage transformers (if used) after
  IEC 61869-3, class 0,5 or better.
- A power transducer after IEC 60688, class 0,5 or better. Another power measurement device
  should have an equivalent accuracy.
- An operating range that covers all positive and negative instantaneous power peaks. As a
  guide for megawatt-size active control turbines the full-scale range should be -25 % to
  +125 % of rated power. Other cases can need a higher range (2017: footnote, 2022: in the
  text), to be checked individually.
- All data periodically reviewed during the test to make sure the range limits were not
  exceeded.

`check_equipment`, `check_range` and `range_exceedance` document these three points.
`u_current_transformers`, `u_voltage_transformers`, `u_power_transducer` and `u_daq_power`
give the components ``u_P,CT``, ``u_P,VT``, ``u_P,PT`` and ``u_dP`` (E.14 to E.16, E.5.5, same
numbering in both editions) for `ventometrics.budget.uncertainty_budget`.

Power in kW.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "REQUIRED_CLASS",
    "RANGE_GUIDE",
    "CT_RATIO_ERROR",
    "check_equipment",
    "check_range",
    "RangeCheck",
    "range_exceedance",
    "ct_limit",
    "u_current_transformers",
    "u_voltage_transformers",
    "u_power_transducer",
    "u_daq_power",
]

#: Minimum accuracy class of current and voltage transformers and power transducer (7.1).
REQUIRED_CLASS = 0.5

#: Guide for the full-scale range of MW-size active control turbines, share of rated power (7.1).
RANGE_GUIDE = (-0.25, 1.25)

#: Limits of ratio error (± % of current) of measuring current transformers over the load as a
#: share of rated current, IEC 61869-2 (Tables 201 and 202). Only the class 0,5 values
#: (0,5 %, 0,75 %, 1,5 % at 100 %, 20 %, 5 %) are quoted in IEC 61400-12-1 E.5.2; check the
#: others against your copy of IEC 61869-2 before using them in a report.
CT_RATIO_ERROR = {
    "0.1": ((0.05, 0.20, 1.00, 1.20), (0.4, 0.2, 0.1, 0.1)),
    "0.2": ((0.05, 0.20, 1.00, 1.20), (0.75, 0.35, 0.2, 0.2)),
    "0.5": ((0.05, 0.20, 1.00, 1.20), (1.5, 0.75, 0.5, 0.5)),
    "1": ((0.05, 0.20, 1.00, 1.20), (3.0, 1.5, 1.0, 1.0)),
    "0.2S": ((0.01, 0.05, 0.20, 1.00, 1.20), (0.75, 0.35, 0.2, 0.2, 0.2)),
    "0.5S": ((0.01, 0.05, 0.20, 1.00, 1.20), (1.5, 0.75, 0.5, 0.5, 0.5)),
}


def _class_value(accuracy_class) -> float:
    """Numeric part of an accuracy class: ``"0.2S"`` -> 0.2, ``"0,5"`` -> 0.5, ``1`` -> 1.0."""
    text = str(accuracy_class).strip().upper().replace(",", ".").rstrip("S")
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"not an accuracy class: {accuracy_class!r}") from None


def check_equipment(ct_class, transducer_class, vt_class=None, *, transducer: bool = True) -> pd.DataFrame:
    """Accuracy classes against 7.1: class 0,5 or better.

    Args:
        ct_class: Class of the current transformers (IEC 61869-2), e.g. ``"0.2S"`` or 0.5.
        transducer_class: Class of the power transducer (IEC 60688), or the equivalent class
            of another power measurement device.
        vt_class: Class of the voltage transformers (IEC 61869-3), None if not used.
        transducer: False if the device is not a power transducer (then 7.1 says "should").

    Returns:
        One row per device: ``device``, ``standard``, ``accuracy_class``, ``required``,
        ``requirement`` (``shall`` or ``should``), ``ok``.

    Example:
        >>> bool(check_equipment("0.2S", 0.2)["ok"].all())
        True
    """
    rows = [("current transformers", "IEC 61869-2", ct_class, "shall")]
    if vt_class is not None:
        rows.append(("voltage transformers", "IEC 61869-3", vt_class, "shall"))
    if transducer:
        rows.append(("power transducer", "IEC 60688", transducer_class, "shall"))
    else:
        rows.append(("power measurement device", "equivalent to IEC 60688", transducer_class, "should"))
    out = pd.DataFrame(rows, columns=["device", "standard", "accuracy_class", "requirement"])
    out.insert(3, "required", f"{REQUIRED_CLASS} or better")
    out["ok"] = [_class_value(c) <= REQUIRED_CLASS for c in out["accuracy_class"]]
    return out


def check_range(range_min: float, range_max: float, p_rated: float, guide=RANGE_GUIDE) -> dict:
    """Full-scale range of the power measurement device against the guide of 7.1.

    The guide (-25 % to +125 % of rated power) is for megawatt-size active control turbines;
    a range that does not cover it is not wrong as such, but needs a reason, and
    `range_exceedance` must show that the limits were not reached.

    Returns:
        ``guide_min``, ``guide_max`` (kW), ``share_min``, ``share_max`` (range as share of
        rated power) and ``covers_guide``.

    Example:
        >>> check_range(-500, 2500, 2000)["covers_guide"]
        True
    """
    if range_max <= range_min:
        raise ValueError("range_max must be above range_min")
    if p_rated <= 0:
        raise ValueError("p_rated must be positive")
    g_min, g_max = guide[0] * p_rated, guide[1] * p_rated
    return {
        "guide_min": g_min,
        "guide_max": g_max,
        "share_min": range_min / p_rated,
        "share_max": range_max / p_rated,
        "covers_guide": bool(range_min <= g_min and range_max >= g_max),
    }


@dataclass(frozen=True)
class RangeCheck:
    """Result of `range_exceedance`.

    Attributes:
        flags: Per record True where the instantaneous maximum or minimum reached a limit.
        n: Number of records checked (both values present).
        n_exceeded: Number of flagged records.
        observed_max: Largest instantaneous power in the data, kW.
        observed_min: Smallest instantaneous power in the data, kW.
        headroom_max: ``range_max - observed_max``, kW.
        headroom_min: ``observed_min - range_min``, kW.
        ok: No record reached a limit.
    """

    flags: pd.Series
    n: int
    n_exceeded: int
    observed_max: float
    observed_min: float
    headroom_max: float
    headroom_min: float
    ok: bool


def range_exceedance(p_max, p_min, range_min: float, range_max: float, *, tolerance: float = 0.0) -> RangeCheck:
    """Check that the instantaneous power stayed inside the range of the device (7.1).

    Use the maximum and minimum of the instantaneous samples per averaging period (the
    10 minute max and min of the power channel), not the means. A clipped signal sits at
    the limit, so a value at or beyond ``limit ∓ tolerance`` counts as reached.

    Args:
        p_max: Maximum per record, kW.
        p_min: Minimum per record, kW.
        range_min, range_max: Full-scale range of the power measurement device, kW.
        tolerance: Margin before the limit as a share of the span, e.g. 0.002.

    Returns:
        `RangeCheck`. Records with a missing value are not flagged and not counted.
    """
    if range_max <= range_min:
        raise ValueError("range_max must be above range_min")
    p_max = pd.Series(p_max, dtype=float)
    p_min = pd.Series(np.asarray(p_min, dtype=float), index=p_max.index)
    tol = tolerance * (range_max - range_min)
    valid = p_max.notna() & p_min.notna()
    flags = valid & ((p_max >= range_max - tol) | (p_min <= range_min + tol))
    obs_max = float(p_max[valid].max()) if valid.any() else np.nan
    obs_min = float(p_min[valid].min()) if valid.any() else np.nan
    return RangeCheck(
        flags=flags,
        n=int(valid.sum()),
        n_exceeded=int(flags.sum()),
        observed_max=obs_max,
        observed_min=obs_min,
        headroom_max=range_max - obs_max,
        headroom_min=obs_min - range_min,
        ok=bool(valid.any() and not flags.any()),
    )


def ct_limit(ct_class, load_share) -> np.ndarray:
    """Ratio error limit of a current transformer in % of current, from `CT_RATIO_ERROR`.

    Linear between the tabulated loads, constant beyond the last one, the first value below
    the first one (more than the standard asks for, so on the safe side).

    Args:
        ct_class: Key of `CT_RATIO_ERROR`, e.g. ``"0.5"`` or ``"0.2S"`` (``0.5`` works too).
        load_share: Current as a share of rated primary current (power share for a fixed voltage).

    Example:
        >>> float(ct_limit("0.5", 0.2))
        0.75
    """
    key = f"{_class_value(ct_class):g}" + ("S" if str(ct_class).strip().upper().endswith("S") else "")
    if key not in CT_RATIO_ERROR:
        raise ValueError(f"unknown class {ct_class!r}, known: {sorted(CT_RATIO_ERROR)}")
    loads, limits = CT_RATIO_ERROR[key]
    return np.interp(np.abs(np.asarray(load_share, dtype=float)), loads, limits)


def u_current_transformers(p, limit_percent=0.75):
    """``u_P,CT,i`` (E.14): the three current transformers fully correlated, rectangular.

    ``u = limit · |P| / √3``. The default 0,75 % is the class 0,5 limit at 20 % load, which
    E.5.2 takes as a good average. For a per bin value pass ``ct_limit(ct_class, P / P_ct)``.
    If the transformers are not operated within their secondary load limits, additional
    uncertainties shall be added (E.5.2).

    Example:
        >>> round(float(u_current_transformers(2000.0)), 2)
        8.66
    """
    return np.asarray(limit_percent, dtype=float) / 100 * np.abs(np.asarray(p, dtype=float)) / np.sqrt(3)


def u_voltage_transformers(p, limit_percent=0.5):
    """``u_P,VT,i`` (E.15): ``limit · |P| / √3``, 0,5 % for class 0,5 at all loads.

    Zero if no voltage transformers are used (E.5.3).

    Example:
        >>> round(float(u_voltage_transformers(2000.0)), 2)
        5.77
    """
    return np.asarray(limit_percent, dtype=float) / 100 * np.abs(np.asarray(p, dtype=float)) / np.sqrt(3)


def u_power_transducer(fiducial: float, class_percent: float = 0.5) -> float:
    """``u_P,PT,i`` (E.16): ``class · fiducial value / √3``, the same for every bin.

    The fiducial value is the rated value of the transducer (IEC 60688), in the example of
    E.5.4 2500 kW, i.e. 125 % of 2000 kW rated power.

    Example:
        >>> round(u_power_transducer(2500.0), 1)
        7.2
    """
    return float(class_percent / 100 * fiducial / np.sqrt(3))


def u_daq_power(span: float, fraction: float = 0.001) -> float:
    """``u_dP,i`` (E.5.5): a share of the full range of the data acquisition channel.

    The default 0,1 % is the lower end of 0,1 % to 0,2 %. As in the example of E.5.5 no
    distribution factor is applied: 0,1 % of 3000 kW gives 3 kW.

    Example:
        >>> u_daq_power(3000.0)
        3.0
    """
    return float(fraction * span)
