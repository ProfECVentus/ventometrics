"""Complete uncertainty budget of a power curve after IEC 61400-12-1, Table D.1 and Table E.2.

Table D.1 is the minimum list of uncertainty components that "shall be included in the
uncertainty analysis". Table E.2 gives each one a symbol, a sensitivity and typical magnitudes.
`uncertainty_budget` goes through every component of Table E.2 for every bin and returns it,
also the ones that are zero, each with its status and reason. A component that applies to the
measurement set-up must get either a value or a reason why it does not apply (E.14: a zero
"should be documented (including the justification)"); otherwise the function stops and lists
what is missing.

Combination per bin (Ed. 3 2022 numbering, Ed. 2 2017 in brackets where it differs):

- ``u_P`` (E.25): current and voltage transformers, power transducer, data acquisition.
- ``u_VHW``: cup or sonic (E.28) or remote sensing device (E.29), with the REWS shear and
  veer components when the rotor equivalent wind speed is used. The detailed REWS
  formulations of E.13.6 to E.13.10 give the values for those two components.
- ``u_VT``: terrain without site calibration, or the site calibration (E.45 after
  IEC 61400-12-3 Corrigendum 1, [E.52]). For ``s_sc`` see below.
- ``u_V`` (E.27, [E.34]): ``u_VHW``, ``u_VT`` and the air density method term.
- ``u_T``, ``u_B``, ``u_RH`` (E.47 to E.52).
- ``u_M`` (E.53, [E.60]).
- Turbulence normalisation: Ed. 3 adds ``u_M,Tinorm`` directly as a power (E.56, E.57). Ed. 2
  has it inside ``u_M`` (E.60), which is multiplied by ``c_V``; the standard does not say how to
  convert the power. Here it is divided by ``c_V`` before it goes into ``u_M``, which gives the
  same contribution as Ed. 3.
- ``u_c = sqrt(s_P² + u_P² + c_V² u_V² + c_T² u_T² + c_B² u_B² + c_RH² u_RH² + c_V² u_M² + u_M,Tinorm²)``
  (E.57). Ed. 2 (E.7) has ``c_V² s_sc²`` in place of ``u_M,Tinorm²``.
- Stall regulated turbines: the air density method term is on the power (``c = 1``), so give it
  in kW (``Rel`` refers to the bin power then).
- Wind direction (vane or remote sensing device): combined and reported in degrees, not part
  of the power uncertainty (note under Table E.2).

The site calibration ``s_sc``: Ed. 3 puts it inside ``u_VT`` (E.45), so it is category B for the
combination and fully correlated in the AEP. Ed. 2 lists it in ``u_VT`` (E.52) and again as a
separate category A term in (E.7). It is counted once: for Ed. 2 as the category A term of (E.7),
uncorrelated between bins, for Ed. 3 inside ``u_VT``.

Correlation between bins (for the AEP, E.58): category A components uncorrelated, every
category B component fully correlated between bins and independent of the others. `aep_inputs`
turns a budget into the input of `ventometrics.powercurve.aep_uncertainty`.

Units: power kW, wind speed m/s, temperature K, pressure hPa, humidity %RH, direction degrees.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "Rel",
    "BudgetConfig",
    "BudgetResult",
    "COMPONENTS",
    "uncertainty_budget",
    "aep_inputs",
]


@dataclass(frozen=True)
class Rel:
    """A value relative to the bin value: ``Rel(0.005)`` is 0.5 % of the bin wind speed for a
    wind speed component, or 0.5 % of the bin power for a power component."""

    fraction: float


@dataclass(frozen=True)
class BudgetConfig:
    """The measurement set-up, which decides which components apply.

    Attributes:
        edition: 2022 (Ed. 3) or 2017 (Ed. 2).
        wind_speed: ``"cup"`` (cup or sonic anemometer) or ``"rsd"`` (remote sensing device).
        wind_direction: ``"vane"`` (vane or sonic) or ``"rsd"``. None follows ``wind_speed``.
        rews: Rotor equivalent wind speed used.
        site_calibration: Site calibration after IEC 61400-12-3 (else terrain without site
            calibration).
        regulation: ``"active"`` (air density method term on the wind speed, ``c = c_V``) or
            ``"stall"`` (on the power, ``c = 1``).
        cold_climate: Measurement in cold climate (E.11.5).
    """

    edition: int = 2022
    wind_speed: str = "cup"
    wind_direction: str | None = None
    rews: bool = False
    site_calibration: bool = True
    regulation: str = "active"
    cold_climate: bool = False

    def __post_init__(self):
        if self.edition not in (2017, 2022):
            raise ValueError("edition must be 2017 or 2022")
        if self.wind_speed not in ("cup", "rsd"):
            raise ValueError("wind_speed must be 'cup' or 'rsd'")
        if self.wind_direction not in (None, "vane", "rsd"):
            raise ValueError("wind_direction must be 'vane' or 'rsd'")
        if self.regulation not in ("active", "stall"):
            raise ValueError("regulation must be 'active' or 'stall'")

    @property
    def direction(self) -> str:
        return self.wind_direction or ("rsd" if self.wind_speed == "rsd" else "vane")


# key, group, category, symbol, description, unit, sensitivity, clause (both editions unless noted)
_CATALOGUE = [
    ("s_P", "A", "A", "s_P,i", "Variability of electric power", "kW", "1", "E.3.2"),
    ("u_P_CT", "P", "B", "u_P,CT,i", "Current transformers", "kW", "1", "E.5.2"),
    ("u_P_VT", "P", "B", "u_P,VT,i", "Voltage transformers", "kW", "1", "E.5.3"),
    ("u_P_PT", "P", "B", "u_P,PT,i", "Power transducer or power measurement device", "kW", "1", "E.5.4"),
    ("u_dP", "P", "B", "u_dP,i", "Data acquisition system, power", "kW", "1", "E.5.5"),
    ("u_VS_precal", "VS", "B", "u_VS,precal,i", "Wind tunnel calibration", "m/s", "c_V", "E.6.3.2"),
    ("u_VS_postcal", "VS", "B", "u_VS,postcal,i", "Post-calibration / in-situ test", "m/s", "c_V", "E.6.3.3"),
    ("u_VS_class", "VS", "B", "u_VS,class,i", "Classification", "m/s", "c_V", "E.6.3.4"),
    ("u_VS_mnt", "VS", "B", "u_VS,mnt,i", "Mounting effects (mast and boom flow distortion)", "m/s", "c_V", "E.6.3.5"),
    ("u_VS_lgt", "VS", "B", "u_VS,lgt,i", "Lightning finial", "m/s", "c_V", "E.6.3.6"),
    ("u_dVS", "VS", "B", "u_dVS,i", "Data acquisition system, wind speed", "m/s", "c_V", "E.6.3.7"),
    ("u_VR_ver", "VR", "B", "u_VR,ver,i", "Verification test for RSD", "m/s", "c_V", "E.7.2"),
    ("u_VR_isc", "VR", "B", "u_VR,isc,i", "In-situ test", "m/s", "c_V", "E.7.3"),
    ("u_VR_class", "VR", "B", "u_VR,class,i", "RSD classification", "m/s", "c_V", "E.7.4"),
    ("u_VR_mnt", "VR", "B", "u_VR,mnt,i", "Mounting effects", "m/s", "c_V", "E.7.5"),
    ("u_VR_flow", "VR", "B", "u_VR,flow,i", "Flow variation across probe volume at same height", "m/s", "c_V", "E.7.6"),
    ("u_VR_mon", "VR", "B", "u_VR,mon,i", "Monitoring test", "m/s", "c_V", "E.7.7"),
    ("u_REWS_shear", "REWS", "B", "u_REWS,shear,i", "Wind shear measurement (REWS)", "m/s", "c_V", "E.8.2"),
    ("u_REWS_veer", "REWS", "B", "u_REWS,veer,i", "Wind veer measurement (REWS)", "m/s", "c_V", "E.8.3"),
    (
        "u_VT_terrain",
        "VT0",
        "B",
        "u_VT,i",
        "Flow distortion due to terrain, no site calibration",
        "m/s",
        "c_V",
        "E.9.1",
    ),
    ("u_VT_precal", "VT", "B", "u_VT,precal,i", "Anemometer calibration before test", "m/s", "c_V", "E.9.2"),
    ("u_VT_postcal", "VT", "B", "u_VT,postcal,i", "Post-calibration / in-situ calibration", "m/s", "c_V", "E.9.3"),
    ("u_VT_class", "VT", "B", "u_VT,class,i", "Anemometer classification", "m/s", "c_V", "E.9.4"),
    ("u_VT_mnt", "VT", "B", "u_VT,mnt,i", "Mounting effects", "m/s", "c_V", "E.9.5"),
    ("u_dVT", "VT", "B", "u_dVT,i", "Data acquisition system, site calibration", "m/s", "c_V", "E.9.6 (2017: E.9.7)"),
    ("u_VT_lgt", "VT", "B", "u_VT,lgt,i", "Lightning finial", "m/s", "c_V", "E.9.7 (2017: E.9.6)"),
    ("u_VT_coc", "VT", "B", "u_VT,coc,i", "Change of correction (adjacent wind direction bins)", "m/s", "c_V", "E.9.8"),
    (
        "u_VT_rmv",
        "VT",
        "B",
        "u_VT,rmv,i",
        "Removal of wind direction sensor after site calibration",
        "m/s",
        "c_V",
        "E.9.9",
    ),
    ("u_VT_sv", "VT", "B", "u_VT,sv,i", "Seasonal variation", "m/s", "c_V", "E.9.10"),
    ("s_sc", "VT", "A", "s_sc", "Statistical variability, site calibration (12-3, 10.1)", "m/s", "c_V", "E.3.3"),
    ("u_AD_method", "AD", "B", "u_AD,method,i", "Air density correction", "m/s", "c_V", "E.10.15"),
    ("u_T_cal", "T", "B", "u_T,cal,i", "Temperature sensor", "K", "c_T", "E.10.3"),
    ("u_T_shield", "T", "B", "u_T,shield,i", "Radiation shielding", "K", "c_T", "E.10.4"),
    ("u_T_mnt", "T", "B", "u_T,mnt,i", "Mounting effects, temperature", "K", "c_T", "E.10.5"),
    ("u_dT", "T", "B", "u_dT,i", "Data acquisition system, temperature", "K", "c_T", "E.10.6"),
    ("u_B_cal", "B", "B", "u_B,cal,i", "Pressure sensor", "hPa", "c_B", "E.10.8"),
    ("u_B_mnt", "B", "B", "u_B,mnt,i", "Mounting effects, pressure", "hPa", "c_B", "E.10.9"),
    ("u_dB", "B", "B", "u_dB,i", "Data acquisition system, pressure", "hPa", "c_B", "E.10.10"),
    ("u_RH_cal", "RH", "B", "u_RH,cal,i", "Humidity sensor", "%RH", "c_RH", "E.10.12"),
    ("u_RH_mnt", "RH", "B", "u_RH,mnt,i", "Mounting effects, humidity", "%RH", "c_RH", "E.10.13"),
    ("u_dRH", "RH", "B", "u_dRH,i", "Data acquisition system, humidity", "%RH", "c_RH", "E.10.14"),
    ("u_M_wc", "M", "B", "u_M,wc,i", "Wind conditions (overall)", "m/s", "c_V", "E.11.2.1"),
    ("u_M_shear", "M", "B", "u_M,shear,i", "Wind conditions, missing shear information", "m/s", "c_V", "E.11.2.2"),
    ("u_M_veer", "M", "B", "u_M,veer,i", "Wind conditions, missing veer information", "m/s", "c_V", "E.11.2.3"),
    ("u_M_upflow", "M", "B", "u_M,upflow,i", "Wind conditions, missing upflow information", "m/s", "c_V", "E.11.2.4"),
    ("u_M_ti", "M", "B", "u_M,ti,i", "Wind conditions, missing turbulence information", "m/s", "c_V", "E.11.2.5"),
    ("u_M_sfx", "M", "B", "u_M,sfx,i", "Seasonal effects", "m/s", "c_V", "E.11.3"),
    ("u_M_tinorm", "TI", "B", "u_M,tinorm,i", "Turbulence normalization (or lack of it)", "kW", "1", "E.11.4"),
    ("u_M_cc", "M", "B", "u_M,cc,i", "Cold climate measurements", "m/s", "c_V", "E.11.5"),
    ("u_WV_cal", "WV", "B", "u_WV,cal,i", "Wind vane calibration", "deg", "none", "E.12.2.1"),
    ("u_WV_nm", "WV", "B", "u_WV,nm,i", "North mark", "deg", "none", "E.12.2.2"),
    ("u_WV_bo", "WV", "B", "u_WV,bo,i", "Boom orientation", "deg", "none", "E.12.2.3"),
    ("u_WV_oe", "WV", "B", "u_WV,oe,i", "Operation (influence of mast)", "deg", "none", "E.12.2.4"),
    ("u_WV_mda", "WV", "B", "u_WV,mda,i", "Magnetic declination angle", "deg", "none", "E.12.2.5"),
    ("u_dWV", "WV", "B", "u_dWV,i", "Data acquisition system, wind direction", "deg", "none", "E.12.2.6"),
    ("u_WR_ver", "WR", "B", "u_WR,ver,i", "Verification test, RSD direction", "deg", "none", "E.12.3.1"),
    ("u_WR_class", "WR", "B", "u_WR,class,i", "Classification, RSD direction", "deg", "none", "IEC 61400-50-2"),
    ("u_WR_mon", "WR", "B", "u_WR,mon,i", "Monitoring test, RSD direction", "deg", "none", "E.12.3.2"),
    ("u_WR_fv", "WR", "B", "u_WR,fv,i", "Flow variation across probe volume, RSD direction", "deg", "none", "E.12.3.3"),
    ("u_WR_align", "WR", "B", "u_WR,align,i", "Alignment", "deg", "none", "E.12.3.4"),
    ("u_WR_mda", "WR", "B", "u_WR,mda,i", "Magnetic declination angle, RSD", "deg", "none", "E.12.3.5"),
    ("u_dWR", "WR", "B", "u_dWR,i", "Data acquisition system, RSD direction", "deg", "none", "E.12.3.6"),
]

#: The component catalogue as a table (Table D.1 rows with the symbols of Table E.2).
COMPONENTS = pd.DataFrame(
    _CATALOGUE, columns=["key", "group", "category", "symbol", "description", "unit", "sensitivity", "clause"]
).set_index("key")
COMPONENTS["correlation"] = np.where(COMPONENTS["category"] == "A", "uncorrelated", "fully correlated (E.58)")
COMPONENTS.loc[COMPONENTS["sensitivity"] == "none", "correlation"] = "not in the power uncertainty"


def _automatic(key: str, group: str, cfg: BudgetConfig) -> tuple[str, str] | None:
    """Status and reason for components that the set-up decides, else None."""
    if key == "u_M_wc":
        return "covered", "E.53 combines the wind conditions through u_M,shear, u_M,veer, u_M,upflow and u_M,ti"
    if group == "VS" and cfg.wind_speed != "cup":
        return "not applicable", "wind speed measured by a remote sensing device, not a cup or sonic anemometer"
    if group == "VR" and cfg.wind_speed != "rsd":
        return "not applicable", "wind speed measured by a cup or sonic anemometer, no remote sensing device"
    if group == "REWS" and not cfg.rews:
        return "not applicable", "hub height wind speed, no rotor equivalent wind speed"
    if group == "VT0" and cfg.site_calibration:
        return "not applicable", "site calibration after IEC 61400-12-3, its components apply instead"
    if group == "VT" and not cfg.site_calibration:
        return "not applicable", "no site calibration, the terrain component u_VT,i applies instead"
    if key == "u_M_ti" and cfg.wind_speed == "cup":
        return "not applicable", "hub height wind speed measured on the meteorological mast (E.11.2.5)"
    if key == "u_M_cc" and not cfg.cold_climate:
        return "not applicable", "no cold climate measurement (E.11.5)"
    if group == "WV" and cfg.direction != "vane":
        return "not applicable", "wind direction measured by a remote sensing device"
    if group == "WR" and cfg.direction != "rsd":
        return "not applicable", "wind direction measured by a vane or sonic anemometer"
    return None


@dataclass(frozen=True)
class BudgetResult:
    """Result of `uncertainty_budget`.

    Attributes:
        table: One row per bin and component of `COMPONENTS`: ``bin``, ``v``, ``p``, the
            catalogue columns, ``u`` (in the component's unit), ``c`` (sensitivity used),
            ``contribution`` (kW), ``status`` (``applied``, ``not applicable``, ``covered`` or
            ``reported only``) and ``reason``.
        summary: One row per bin with the combined quantities ``s_P``, ``u_P``, ``u_VHW``,
            ``u_VT``, ``u_AD``, ``u_V``, ``u_T``, ``u_B``, ``u_RH``, ``u_M``, ``u_M_tinorm``,
            ``type_a``, ``type_b``, ``combined`` (power quantities in kW, wind speed quantities in
            m/s) and ``u_WD`` (degrees).
        config: The set-up used.
    """

    table: pd.DataFrame
    summary: pd.DataFrame
    config: BudgetConfig


def _rss(*parts):
    return np.sqrt(sum(np.asarray(p, dtype=float) ** 2 for p in parts))


def uncertainty_budget(
    bins: pd.DataFrame,
    values: Mapping,
    *,
    c_v,
    c_t,
    c_b,
    c_rh,
    config: BudgetConfig | None = None,
    not_applicable: Mapping[str, str] | None = None,
) -> BudgetResult:
    """Uncertainty budget per bin and component, IEC 61400-12-1 Table D.1 and Table E.2.

    Args:
        bins: Reported bins with ``v``, ``p`` and ``s_p`` (from
            `ventometrics.powercurve.power_curve_bins` and `reported_bins`). ``s_p`` is the
            category A ``s_P,i``.
        values: Standard uncertainty per component key of `COMPONENTS`: a number, an array
            per bin, or `Rel` for wind speed and power components. Coverage factor 1.
        c_v, c_t, c_b, c_rh: Sensitivities per bin (`ventometrics.powercurve.sensitivity_wind_speed`
            and `sensitivity_air`). For the power curve the central difference, for the AEP the
            backward difference (Table E.10).
        config: The set-up, default `BudgetConfig()` (Ed. 3, cup, site calibration).
        not_applicable: Reason per component key that is set to zero (E.14).

    Returns:
        `BudgetResult`.

    Raises:
        ValueError: A component that applies has neither a value nor a reason, a key is
            unknown, a key has both, or `Rel` is used for a unit other than m/s and kW.
    """
    cfg = config or BudgetConfig()
    reasons = dict(not_applicable or {})
    unknown = sorted((set(values) | set(reasons)) - set(COMPONENTS.index))
    if unknown:
        raise ValueError(f"unknown component keys: {unknown}")
    both = sorted(set(values) & set(reasons))
    if both:
        raise ValueError(f"value and not_applicable given for: {both}")

    v = bins["v"].to_numpy(dtype=float)
    p = bins["p"].to_numpy(dtype=float)
    n = v.size
    sens = {
        "1": np.ones(n),
        "c_V": np.broadcast_to(np.asarray(c_v, dtype=float), (n,)),
        "c_T": np.broadcast_to(np.asarray(c_t, dtype=float), (n,)),
        "c_B": np.broadcast_to(np.asarray(c_b, dtype=float), (n,)),
        "c_RH": np.broadcast_to(np.asarray(c_rh, dtype=float), (n,)),
        "none": np.full(n, np.nan),
    }

    missing, u_of, status_of = [], {}, {}
    for key, row in COMPONENTS.iterrows():
        auto = _automatic(key, row["group"], cfg)
        if key == "s_P":
            u_of[key] = bins["s_p"].to_numpy(dtype=float)
            status_of[key] = ("applied", "category A from the bin data, column s_p (E.3.2)")
        elif key in values:
            val = values[key]
            if isinstance(val, Rel):
                unit = "kW" if key == "u_AD_method" and cfg.regulation == "stall" else row["unit"]
                if unit not in ("m/s", "kW"):
                    raise ValueError(f"Rel is only for m/s and kW components, not for {key} ({unit})")
                val = val.fraction * (v if unit == "m/s" else p)
            u_of[key] = np.abs(np.broadcast_to(np.asarray(val, dtype=float), (n,)))
            status_of[key] = ("reported only" if row["sensitivity"] == "none" else "applied", "")
            if auto is not None and auto[0] == "not applicable":
                raise ValueError(f"{key} does not apply to this set-up ({auto[1]}), remove the value")
        elif key in reasons:
            u_of[key] = np.zeros(n)
            status_of[key] = ("not applicable", reasons[key])
        elif auto is not None:
            u_of[key] = np.zeros(n)
            status_of[key] = auto
        else:
            missing.append(f"{key} ({row['symbol']}, {row['description']})")
    if missing:
        raise ValueError("no value and no reason for:\n  " + "\n  ".join(missing))

    # sensitivity actually used per component
    c_of = {key: sens[row["sensitivity"]] for key, row in COMPONENTS.iterrows()}
    if cfg.regulation == "stall":
        c_of["u_AD_method"] = sens["1"]
    tinorm = u_of["u_M_tinorm"]
    if cfg.edition == 2017:
        # in u_M (E.60), multiplied by c_V: divide the power by c_V first (same contribution as Ed. 3)
        with np.errstate(divide="ignore", invalid="ignore"):
            u_of["u_M_tinorm"] = np.where(tinorm > 0, tinorm / np.abs(sens["c_V"]), 0.0)
        c_of["u_M_tinorm"] = sens["c_V"]

    def group(*names):
        keys = COMPONENTS.index[COMPONENTS["group"].isin(names)]
        return _rss(*(u_of[k] for k in keys)) if len(keys) else np.zeros(n)

    u_p = group("P")
    u_vhw = _rss(group("VS" if cfg.wind_speed == "cup" else "VR"), group("REWS"))
    if not cfg.site_calibration:
        u_vt = group("VT0")
    elif cfg.edition == 2022:
        u_vt = group("VT")  # s_sc inside u_VT (E.45)
    else:
        u_vt = _rss(*(u_of[k] for k in COMPONENTS.index[COMPONENTS["group"] == "VT"] if k != "s_sc"))
    u_ad = u_of["u_AD_method"]
    u_v = _rss(u_vhw, u_vt, u_ad) if cfg.regulation == "active" else _rss(u_vhw, u_vt)
    u_t, u_b, u_rh = group("T"), group("B"), group("RH")
    m_keys = ["u_M_shear", "u_M_veer", "u_M_upflow", "u_M_ti", "u_M_sfx", "u_M_cc"]
    if cfg.edition == 2017:
        m_keys.append("u_M_tinorm")
    u_m = _rss(*(u_of[k] for k in m_keys))
    u_tinorm_kw = tinorm if cfg.edition == 2022 else np.zeros(n)
    cv, ct, cb, crh = sens["c_V"], sens["c_T"], sens["c_B"], sens["c_RH"]
    stall_ad = u_ad if cfg.regulation == "stall" else np.zeros(n)  # already kW
    type_b = _rss(u_p, cv * u_v, ct * u_t, cb * u_b, crh * u_rh, cv * u_m, u_tinorm_kw, stall_ad)
    type_a = u_of["s_P"] if cfg.edition == 2022 else np.hypot(u_of["s_P"], sens["c_V"] * u_of["s_sc"])
    u_wd = group("WV") if cfg.direction == "vane" else group("WR")

    summary = pd.DataFrame(
        {
            "v": v,
            "p": p,
            "s_P": u_of["s_P"],
            "u_P": u_p,
            "u_VHW": u_vhw,
            "u_VT": u_vt,
            "u_AD": u_ad,
            "u_V": u_v,
            "u_T": u_t,
            "u_B": u_b,
            "u_RH": u_rh,
            "u_M": u_m,
            "u_M_tinorm": u_tinorm_kw,
            "type_a": type_a,
            "type_b": type_b,
            "combined": np.hypot(type_a, type_b),
            "u_WD": u_wd,
        },
        index=bins.index,
    )

    rows = []
    for key, row in COMPONENTS.iterrows():
        status, reason = status_of[key]
        c = c_of[key]
        contribution = np.where(np.isfinite(c), np.abs(c * u_of[key]), np.nan)
        for i in range(n):
            rows.append(
                {
                    "bin": bins.index[i],
                    "v": v[i],
                    "p": p[i],
                    "key": key,
                    **row.to_dict(),
                    "u": u_of[key][i],
                    "c": c[i],
                    "contribution": contribution[i],
                    "status": status,
                    "reason": reason,
                }
            )
    table = pd.DataFrame(rows)
    return BudgetResult(table, summary, cfg)


def aep_inputs(result: BudgetResult) -> tuple[np.ndarray, dict]:
    """Category A and the category B contributions of a budget, for `powercurve.aep_uncertainty`.

    Every category B component that enters the power uncertainty becomes one entry, already in
    kW, so `aep_uncertainty(..., correlation="components")` treats it as fully correlated between
    bins and independent of the others (E.58). Build the budget with the backward difference
    ``c_V`` for this (Table E.10).

    Returns:
        ``(type_a, components)``: category A per bin (``s_P``, for Ed. 2 together with
        ``c_V s_sc``) and ``{key: contribution per bin in kW}``.
    """
    t = result.table
    in_b = t["category"] == "B"
    if result.config.edition == 2022:
        in_b |= t["key"] == "s_sc"  # part of u_VT, fully correlated (E.45, E.58)
    b = t[in_b]
    b = b[(b["status"] == "applied") & (b["key"] != "s_P")]
    comps = {
        k: g.sort_values("bin")["contribution"].to_numpy(dtype=float)
        for k, g in b.groupby("key", sort=False)
        if np.any(g["contribution"].to_numpy() > 0)
    }
    return result.summary["type_a"].to_numpy(dtype=float), comps
