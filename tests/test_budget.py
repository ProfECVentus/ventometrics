"""Tests for ventometrics.budget (synthetic values only)."""

import numpy as np
import pandas as pd
import pytest

from ventometrics import budget as bd
from ventometrics import powercurve as pc

BINS = pd.DataFrame(
    {
        "v": [5.0, 8.0, 11.0],
        "p": [300.0, 1100.0, 1900.0],
        "s_p": [5.0, 8.0, 4.0],
    }
)
C_V = np.array([250.0, 300.0, 120.0])
C_T = np.array([-1.0, -3.8, -6.5])
C_B = np.array([0.3, 1.1, 2.0])
C_RH = np.array([-0.05, -0.2, -0.3])
SENS = {"c_v": C_V, "c_t": C_T, "c_b": C_B, "c_rh": C_RH}

# cup, site calibration, Ed. 3: every component that the set-up does not decide
VALUES = {
    "u_P_CT": bd.Rel(0.0035 / np.sqrt(3)),
    "u_P_VT": bd.Rel(0.0025 / np.sqrt(3)),
    "u_P_PT": 3.5,
    "u_dP": 1.0,
    "u_VS_precal": 0.05,
    "u_VS_postcal": 0.03,
    "u_VS_class": bd.Rel(0.01),
    "u_VS_mnt": bd.Rel(0.005),
    "u_dVS": 0.01,
    "u_VT_precal": 0.05,
    "u_VT_postcal": 0.03,
    "u_VT_class": bd.Rel(0.01),
    "u_VT_mnt": bd.Rel(0.005),
    "u_dVT": 0.01,
    "u_VT_rmv": bd.Rel(0.001),
    "s_sc": [0.04, 0.05, 0.06],
    "u_AD_method": bd.Rel(0.0025),
    "u_T_cal": 0.1,
    "u_T_shield": 0.3,
    "u_T_mnt": 0.05,
    "u_dT": 0.05,
    "u_B_cal": 0.3,
    "u_B_mnt": 0.1,
    "u_dB": 0.05,
    "u_RH_cal": 2.0,
    "u_RH_mnt": 0.5,
    "u_dRH": 0.2,
    "u_M_shear": [0.02, 0.03, 0.02],
    "u_M_veer": [0.01, 0.015, 0.01],
    "u_M_sfx": bd.Rel(0.003),
    "u_M_tinorm": [4.0, 6.0, 2.0],
    "u_WV_cal": 1.0,
    "u_WV_nm": 1.0,
    "u_WV_bo": 0.5,
    "u_WV_oe": 0.3,
    "u_WV_mda": 0.2,
    "u_dWV": 0.1,
}
REASONS = {
    "u_VS_lgt": "side mounted anemometer, no lightning finial",
    "u_VT_lgt": "side mounted anemometer, no lightning finial",
    "u_VT_coc": "bins with a correction change above 2 % removed (E.14)",
    "u_VT_sv": "site calibration and test in the same season",
    "u_M_upflow": "upflow measured, no normalisation",
}


def _budget(**kw):
    values = kw.pop("values", VALUES)
    reasons = kw.pop("not_applicable", REASONS)
    return bd.uncertainty_budget(BINS, values, not_applicable=reasons, **SENS, **kw)


def test_catalogue_covers_table_e2():
    cat = bd.COMPONENTS
    assert cat.index.is_unique
    assert set(cat["category"]) == {"A", "B"}
    assert set(cat.index[cat["category"] == "A"]) == {"s_P", "s_sc"}
    assert (cat.loc[cat["group"].isin(["WV", "WR"]), "correlation"] == "not in the power uncertainty").all()
    assert {"u_REWS_shear", "u_VR_flow", "u_M_cc", "u_WR_align"} <= set(cat.index)


def test_every_component_reported_per_bin():
    res = _budget()
    t = res.table
    assert len(t) == len(bd.COMPONENTS) * len(BINS)
    assert set(t["status"]) == {"applied", "not applicable", "covered", "reported only"}
    na = t[t["status"] == "not applicable"]
    assert (na["u"] == 0).all()
    assert (na["reason"].str.len() > 0).all()
    assert t.loc[t["key"] == "u_VR_ver", "reason"].iloc[0].startswith("wind speed measured by a cup")
    assert t.loc[t["key"] == "u_VT_coc", "reason"].iloc[0] == REASONS["u_VT_coc"]


def test_missing_component_is_listed():
    values = dict(VALUES)
    del values["u_T_shield"], values["u_dP"]
    with pytest.raises(ValueError, match=r"u_dP .*\n.*u_T_shield"):
        _budget(values=values)


def test_input_errors():
    with pytest.raises(ValueError, match="unknown"):
        _budget(values={**VALUES, "u_xyz": 1.0})
    with pytest.raises(ValueError, match="value and not_applicable"):
        _budget(not_applicable={**REASONS, "u_dP": "x"})
    with pytest.raises(ValueError, match="does not apply"):
        _budget(values={**VALUES, "u_VR_ver": 0.1})
    with pytest.raises(ValueError, match="Rel is only"):
        _budget(values={**VALUES, "u_T_cal": bd.Rel(0.01)})
    for bad in ({"edition": 2005}, {"wind_speed": "x"}, {"wind_direction": "x"}, {"regulation": "x"}):
        with pytest.raises(ValueError):
            bd.BudgetConfig(**bad)


def test_combination_2022_by_hand():
    res = _budget()
    s = res.summary
    v, p = BINS["v"].to_numpy(), BINS["p"].to_numpy()
    u_p = np.sqrt((0.0035 / np.sqrt(3) * p) ** 2 + (0.0025 / np.sqrt(3) * p) ** 2 + 3.5**2 + 1.0**2)
    u_vs = np.sqrt(0.05**2 + 0.03**2 + (0.01 * v) ** 2 + (0.005 * v) ** 2 + 0.01**2)
    ssc = np.array([0.04, 0.05, 0.06])
    u_vt = np.sqrt(0.05**2 + 0.03**2 + (0.01 * v) ** 2 + (0.005 * v) ** 2 + 0.01**2 + (0.001 * v) ** 2 + ssc**2)
    u_v = np.sqrt(u_vs**2 + u_vt**2 + (0.0025 * v) ** 2)
    u_t = np.sqrt(0.1**2 + 0.3**2 + 0.05**2 + 0.05**2)
    u_b = np.sqrt(0.3**2 + 0.1**2 + 0.05**2)
    u_rh = np.sqrt(2.0**2 + 0.5**2 + 0.2**2)
    u_m = np.sqrt(np.array([0.02, 0.03, 0.02]) ** 2 + np.array([0.01, 0.015, 0.01]) ** 2 + (0.003 * v) ** 2)
    tin = np.array([4.0, 6.0, 2.0])
    type_b = np.sqrt(
        u_p**2 + (C_V * u_v) ** 2 + (C_T * u_t) ** 2 + (C_B * u_b) ** 2 + (C_RH * u_rh) ** 2 + (C_V * u_m) ** 2 + tin**2
    )
    np.testing.assert_allclose(s["u_P"], u_p)
    np.testing.assert_allclose(s["u_VHW"], u_vs)
    np.testing.assert_allclose(s["u_VT"], u_vt)
    np.testing.assert_allclose(s["u_V"], u_v)
    np.testing.assert_allclose(s["u_M"], u_m)
    np.testing.assert_allclose(s["u_M_tinorm"], tin)
    np.testing.assert_allclose(s["type_a"], BINS["s_p"])
    np.testing.assert_allclose(s["type_b"], type_b)
    np.testing.assert_allclose(s["combined"], np.hypot(BINS["s_p"], type_b))
    np.testing.assert_allclose(s["u_WD"], np.sqrt(1 + 1 + 0.25 + 0.09 + 0.04 + 0.01))


def test_same_as_combine_bin_uncertainty():
    res = _budget()
    s = res.summary
    ref = pc.combine_bin_uncertainty(
        BINS["s_p"],
        {
            "u_p": s["u_P"],
            "u_v": (C_V, s["u_V"]),
            "u_t": (C_T, s["u_T"]),
            "u_b": (C_B, s["u_B"]),
            "u_rh": (C_RH, s["u_RH"]),
            "u_m": (C_V, s["u_M"]),
            "u_tinorm": s["u_M_tinorm"],
        },
    )
    np.testing.assert_allclose(s["combined"], ref["combined"])


def test_2017_same_total_tinorm_moves_ssc_to_type_a():
    r22 = _budget()
    r17 = _budget(config=bd.BudgetConfig(edition=2017))
    s17, s22 = r17.summary, r22.summary
    # u_M,tinorm divided by c_V inside u_M: same contribution
    tin = r17.table[r17.table["key"] == "u_M_tinorm"]
    np.testing.assert_allclose(tin["contribution"], [4.0, 6.0, 2.0])
    np.testing.assert_allclose(tin["u"], np.array([4.0, 6.0, 2.0]) / C_V)
    assert (s17["u_M_tinorm"] == 0).all()
    # s_sc as category A (E.7), not inside u_VT
    ssc = np.array([0.04, 0.05, 0.06])
    np.testing.assert_allclose(s17["type_a"], np.hypot(BINS["s_p"], C_V * ssc))
    np.testing.assert_allclose(s17["u_VT"] ** 2, s22["u_VT"] ** 2 - ssc**2)
    np.testing.assert_allclose(s17["combined"], s22["combined"])


def test_no_site_calibration_and_rsd_rews():
    values = {
        k: v for k, v in VALUES.items() if not k.startswith(("u_VT", "u_dVT", "s_sc", "u_VS", "u_dVS", "u_WV", "u_dWV"))
    }
    values |= {
        "u_VT_terrain": bd.Rel(0.02),
        "u_VR_ver": bd.Rel(0.02),
        "u_VR_isc": bd.Rel(0.01),
        "u_VR_class": bd.Rel(0.015),
        "u_VR_mnt": 0.01,
        "u_VR_flow": bd.Rel(0.005),
        "u_VR_mon": bd.Rel(0.005),
        "u_REWS_shear": 0.03,
        "u_REWS_veer": 0.02,
        "u_M_ti": bd.Rel(0.01),
        "u_WR_ver": 2.0,
        "u_WR_class": 1.0,
        "u_WR_mon": 1.0,
        "u_WR_fv": 1.0,
        "u_WR_align": 1.0,
        "u_WR_mda": 0.2,
        "u_dWR": 0.1,
    }
    cfg = bd.BudgetConfig(wind_speed="rsd", rews=True, site_calibration=False)
    res = _budget(values=values, not_applicable={"u_M_upflow": "measured"}, config=cfg)
    v = BINS["v"].to_numpy()
    u_vr = np.sqrt((0.02 * v) ** 2 + (0.01 * v) ** 2 + (0.015 * v) ** 2 + 0.01**2 + 2 * (0.005 * v) ** 2)
    np.testing.assert_allclose(res.summary["u_VHW"], np.sqrt(u_vr**2 + 0.03**2 + 0.02**2))
    np.testing.assert_allclose(res.summary["u_VT"], 0.02 * v)
    st = res.table.set_index("key")["status"]
    assert st["u_VT_precal"].iloc[0] == "not applicable"
    assert st["u_WV_cal"].iloc[0] == "not applicable"
    assert st["u_WR_ver"].iloc[0] == "reported only"


def test_stall_air_density_on_power_and_cold_climate():
    cfg = bd.BudgetConfig(regulation="stall", cold_climate=True)
    values = {**VALUES, "u_M_cc": 0.05}
    res = _budget(values=values, config=cfg)
    ad = res.table[res.table["key"] == "u_AD_method"]
    np.testing.assert_allclose(ad["u"], 0.0025 * BINS["p"])  # Rel of the power
    np.testing.assert_allclose(ad["c"], 1.0)
    ref = _budget()
    assert (res.summary["u_V"] < ref.summary["u_V"]).all()
    assert (res.summary["u_M"] > ref.summary["u_M"]).all()


def test_aep_inputs_correlation():
    for edition in (2022, 2017):
        res = _budget(config=bd.BudgetConfig(edition=edition))
        type_a, comps = bd.aep_inputs(res)
        assert ("s_sc" in comps) == (edition == 2022)
        assert not any(k.startswith(("u_WV", "u_VR", "u_VS_lgt")) for k in comps)
        np.testing.assert_allclose(type_a, res.summary["type_a"])
        # per bin the components rebuild type B
        rss = np.sqrt(sum(c**2 for c in comps.values()))
        np.testing.assert_allclose(rss, res.summary["type_b"])
        u = pc.aep_uncertainty(BINS["v"], 8.0, type_a, comps, correlation="components")
        assert u["total"] > 0
