"""IEC power performance modules.

Reference values come from the MEASNET proficiency test 26pp01 round 2 (published inputs of
Tables AEP.1, IS, O, SC) and from Tables E.3 and E.4 of IEC 61400-12-1:2022. Everything
else uses synthetic data.
"""

import io

import numpy as np
import pandas as pd
import pytest

import ventometrics as vm
from ventometrics import anemometer, filters, powercurve, site, sitecal

# ---- MEASNET PT 26pp01 R2, Table AEP.1 (bins 2 to 31, inputs) ----------------------------
AEP1 = pd.read_csv(
    io.StringIO(
        """bin,Vn,Pn,n,sA,T_C,B_hPa,RH,uP,uVS,uT,uB,uRH,uM
2,2.21,-15.78,42,0.49,12.33,906.20,59.56,12.99,0.139,2.32,0.33,5.1,0.017
3,2.67,23.15,38,6.96,12.16,907.35,57.06,12.99,0.141,2.32,0.33,5.1,0.021
4,3.00,56.97,36,6.23,10.78,906.19,55.68,12.99,0.143,2.32,0.33,5.1,0.017
5,3.52,122.28,45,7.53,11.74,908.49,62.53,13.00,0.145,2.32,0.33,5.1,0.042
6,3.98,198.63,42,12.99,12.46,908.07,59.77,13.02,0.148,2.32,0.33,5.1,0.038
7,4.49,305.73,55,12.97,13.77,908.36,59.58,13.06,0.150,2.32,0.33,5.1,0.066
8,5.02,433.87,47,13.71,13.13,904.79,57.84,13.13,0.153,2.32,0.33,5.1,0.083
9,5.55,592.71,53,17.67,14.92,904.23,62.12,13.24,0.155,2.32,0.33,5.1,0.085
10,5.96,776.85,44,22.59,10.93,904.11,62.25,13.42,0.158,2.32,0.33,5.1,0.088
11,6.48,1002.78,60,21.25,10.64,904.04,57.86,13.71,0.161,2.32,0.33,5.1,0.109
12,6.95,1262.03,66,22.66,12.43,908.79,60.60,14.09,0.163,2.32,0.33,5.1,0.110
13,7.55,1577.77,64,28.70,14.73,907.64,58.67,14.68,0.166,2.32,0.33,5.1,0.122
14,7.97,1904.64,83,28.95,12.04,908.65,58.41,15.39,0.169,2.32,0.33,5.1,0.138
15,8.52,2293.53,90,31.45,10.40,904.21,61.76,16.35,0.172,2.32,0.33,5.1,0.149
16,9.05,2705.83,116,28.46,12.12,907.26,59.86,17.49,0.175,2.32,0.33,5.1,0.154
17,9.45,3055.38,121,25.49,11.57,905.43,59.27,18.54,0.178,2.32,0.33,5.1,0.175
18,10.01,3409.76,148,25.63,13.95,905.78,61.80,19.67,0.181,2.32,0.33,5.1,0.184
19,10.48,3703.75,176,20.68,10.92,907.52,60.09,20.64,0.185,2.32,0.33,5.1,0.198
20,11.00,3921.62,158,16.78,10.58,908.56,61.72,21.38,0.187,2.32,0.33,5.1,0.205
21,11.46,4047.10,162,14.48,14.82,908.67,57.05,21.81,0.191,2.32,0.33,5.1,0.216
22,11.98,4134.90,159,9.47,12.61,904.08,61.51,22.12,0.194,2.32,0.33,5.1,0.228
23,12.52,4187.77,172,4.98,10.94,904.89,58.90,22.31,0.197,2.32,0.33,5.1,0.226
24,13.00,4194.25,135,1.73,13.02,904.60,56.74,22.33,0.201,2.32,0.33,5.1,0.244
25,13.45,4178.59,122,1.16,10.31,907.35,56.37,22.27,0.204,2.32,0.33,5.1,0.245
26,14.02,4209.10,73,1.11,14.27,908.13,57.31,22.38,0.207,2.32,0.33,5.1,0.263
27,14.51,4204.74,37,1.07,11.12,905.05,60.36,22.37,0.211,2.32,0.33,5.1,0.271
28,15.03,4213.46,18,1.18,14.75,909.83,56.38,22.40,0.214,2.32,0.33,5.1,0.279
29,15.45,4181.01,11,1.38,12.44,907.94,55.89,22.28,0.218,2.32,0.33,5.1,0.279
30,16.04,4216.13,5,1.57,11.29,907.53,57.58,22.41,0.221,2.32,0.33,5.1,0.293
31,16.49,4197.47,3,1.95,12.90,905.46,55.42,22.34,0.225,2.32,0.33,5.1,0.296
"""
    ),
    index_col="bin",
)
AEP_MEAS = [3674447, 6849863, 10347265, 13477759, 15796371, 17192366, 17779469, 17755278]
AEP_EXT = [3674505, 6856997, 10442346, 13917025, 16939235, 19314211, 20972946, 21949222]
U_AEP = [436781, 645709, 783503, 839532, 835956, 797760, 742978, 682573]


def test_aep_matches_measnet_round_robin():
    table = powercurve.aep_table(AEP1["Vn"], AEP1["Pn"], cut_out=21.0)
    np.testing.assert_allclose(table["aep_measured"], AEP_MEAS, atol=0.6)
    np.testing.assert_allclose(table["aep_extrapolated"], AEP_EXT, atol=0.6)
    assert table["complete"].tolist() == [True] * 4 + [False] * 4
    hours = 8760 * powercurve.bin_probabilities(AEP1["Vn"], 5.0)
    assert hours[0] == pytest.approx(477.212752, abs=1e-6) and hours[-1] == pytest.approx(0.997285, abs=1e-6)


def _aep_components():
    c_v = powercurve.sensitivity_wind_speed(AEP1["Vn"], AEP1["Pn"], scheme="backward")
    air = powercurve.sensitivity_air(c_v, AEP1["Vn"], AEP1["T_C"], AEP1["B_hPa"], AEP1["RH"])
    comps = {
        "uP": AEP1["uP"].to_numpy(),
        "uVS": (c_v, AEP1["uVS"]),
        "uVT": (c_v, 0.02 * AEP1["Vn"]),
        "uT": (air["c_t"], AEP1["uT"]),
        "uB": (air["c_b"], AEP1["uB"]),
        "uRH": (air["c_rh"], AEP1["uRH"]),
        "uM": (c_v, AEP1["uM"]),
    }
    return c_v, air, comps


def test_sensitivities_match_measnet_round_robin():
    c_v, air, _ = _aep_components()
    rho = powercurve.density_derivatives(AEP1["T_C"], AEP1["B_hPa"], AEP1["RH"])["rho"]
    assert rho[0] == pytest.approx(1.1020, abs=5e-5) and rho[15] == pytest.approx(1.1042, abs=5e-5)
    assert c_v[0] == pytest.approx(-31.56) and c_v[15] == pytest.approx(873.875)
    assert air["c_t"].iloc[15] == pytest.approx(-10.2435, abs=5e-5)
    assert air["c_b"].iloc[15] == pytest.approx(3.0503, abs=5e-5)
    assert air["c_rh"].iloc[15] == pytest.approx(-0.1536, abs=5e-5)


def test_aep_uncertainty_matches_measnet_round_robin():
    _, _, comps = _aep_components()
    totals = [powercurve.aep_uncertainty(AEP1["Vn"], a, AEP1["sA"], comps)["total"] for a in range(4, 12)]
    np.testing.assert_allclose(totals, U_AEP, atol=0.6)
    parts = powercurve.aep_uncertainty(AEP1["Vn"], 4, AEP1["sA"], comps)
    assert parts["type_a"] == pytest.approx(28330, abs=0.6)
    assert parts["components"]["uVS"] == pytest.approx(301574, abs=0.6)


def test_aep_uncertainty_correlation_models():
    v = np.array([4.0, 5.0, 6.0])
    one = {"u": (np.array([100.0, 200.0, 300.0]), 0.1)}
    a, b = (powercurve.aep_uncertainty(v, 6, [1.0, 1.0, 1.0], one, corr)["total"] for corr in ("components", "full"))
    assert a == pytest.approx(b)  # with one component both models agree
    two = {"x": (1.0, [10.0, 0.0, 0.0]), "y": (1.0, [0.0, 10.0, 0.0])}
    comp = powercurve.aep_uncertainty(v, 6, [0, 0, 0], two, "components")["total"]
    full = powercurve.aep_uncertainty(v, 6, [0, 0, 0], two, "full")["total"]
    assert full > comp
    with pytest.raises(ValueError):
        powercurve.aep_uncertainty(v, 6, [0, 0, 0], two, "foo")


def test_shear_and_veer_factors_reproduce_tables_e3_e4():
    e3 = [
        abs(powercurve.shear_factor(0.5, h, d, alpha_upper=0.0) - 1) / np.sqrt(3) * 100
        for h, d in [(60, 60), (60, 80), (100, 80), (120, 80), (100, 120), (150, 120)]
    ]
    np.testing.assert_allclose(np.round(e3, 1), [3.0, 3.9, 2.4, 2.0, 3.5, 2.4])
    e4 = [
        abs(powercurve.veer_factor(40, 100, d) - 1) / np.sqrt(3) * 100
        for d in [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
    ]
    np.testing.assert_allclose(e4, [0.04, 0.1, 0.3, 0.6, 0.9, 1.2, 1.7, 2.1, 2.7, 3.2], atol=0.06)
    per_bin = powercurve.shear_factor(np.array([0.0, 0.2]), 80, 100)
    assert per_bin[0] == pytest.approx(1.0) and per_bin[1] != pytest.approx(1.0)
    assert powercurve.method_uncertainty(1.03, 10.0) == pytest.approx(0.3 / np.sqrt(3))


def test_power_curve_bins_and_database():
    rng = np.random.default_rng(1)
    v = rng.uniform(1.6, 18, 6000)
    p = np.clip(2000 * ((v - 3) / 9) ** 3, 0, 2000)
    rho = np.full(v.size, 1.20)
    bins = powercurve.power_curve_bins(v, p, extra={"rho": rho})
    assert bins.index.min() == 3 and (bins["rho"] == 1.2).all()
    assert bins.loc[16, "bin_centre"] == 8.0 and bins["complete"].all()
    rep = powercurve.reported_bins(bins)
    assert rep.index.min() == 3 and rep.index.max() == bins.index.max()
    check = powercurve.database_check(bins, rated_power=2000, cut_in=3.0)
    assert check["v_85"] == pytest.approx(3 + 9 * 0.85 ** (1 / 3), abs=0.05)
    assert check["hours"] == pytest.approx(1000) and check["hours_ok"]
    assert check["range_ok"] and check["ok"]
    gappy = bins.drop(index=20)
    assert powercurve.reported_bins(gappy).index.max() == 19
    assert len(powercurve.reported_bins(bins.assign(complete=False))) == 0
    assert powercurve.bin_number([0.25, 0.74, 0.75]).tolist() == [1, 1, 2]
    assert powercurve.normalise_power(1000.0, 1.1, 1.225) == pytest.approx(1000 * 1.225 / 1.1)
    assert powercurve.u_air_density_method([8.0], [8.1]).tolist() == pytest.approx([0.05])


def test_sensitivity_schemes_and_regulation():
    v = np.array([4.0, 5.0, 6.0, 7.0])
    p = np.array([100.0, 300.0, 600.0, 1000.0])
    np.testing.assert_allclose(powercurve.sensitivity_wind_speed(v, p), [200.0, 250.0, 350.0, 400.0])
    np.testing.assert_allclose(powercurve.sensitivity_wind_speed(v, p, "backward"), [200.0, 200.0, 300.0, 400.0])
    assert np.isnan(powercurve.sensitivity_wind_speed([5.0], [1.0])).all()
    with pytest.raises(ValueError):
        powercurve.sensitivity_wind_speed(v, p, "foo")
    stall = powercurve.sensitivity_air(None, v, 15.0, 1013.25, 0.0, power=p, regulation="stall")
    rho = vm.air_density(15.0, 1013.25)
    assert stall["c_t"].iloc[0] == pytest.approx(100.0 / rho * rho / 288.15)  # dry air: d rho / dT = -rho / T
    with pytest.raises(ValueError):
        powercurve.sensitivity_air(None, v, 15.0, 1013.25, regulation="stall")
    with pytest.raises(ValueError):
        powercurve.sensitivity_air(v, v, 15.0, 1013.25, regulation="foo")


def test_density_derivatives_numerically():
    t, b, rh, h = 12.0, 950.0, 70.0, 1e-4
    d = powercurve.density_derivatives(t, b, rh)
    assert d["rho"] == pytest.approx(vm.air_density(t, b, rh))
    assert d["d_temp"] == pytest.approx(
        (vm.air_density(t + h, b, rh) - vm.air_density(t - h, b, rh)) / (2 * h), rel=1e-6
    )
    assert d["d_pressure"] == pytest.approx(
        (vm.air_density(t, b + h, rh) - vm.air_density(t, b - h, rh)) / (2 * h), rel=1e-6
    )
    assert d["d_rh"] == pytest.approx((vm.air_density(t, b, rh + h) - vm.air_density(t, b, rh - h)) / (2 * h), rel=1e-6)


def test_combine_bin_uncertainty():
    out = powercurve.combine_bin_uncertainty([3.0, 4.0], {"u_p": [4.0, 3.0], "u_v": ([10.0, 0.0], 0.0)})
    np.testing.assert_allclose(out["type_b"], [4.0, 3.0])
    np.testing.assert_allclose(out["combined"], [5.0, 5.0])
    assert powercurve.combine_bin_uncertainty([1.0], {})["type_b"].tolist() == [0.0]


# ---- anemometer (IEC 61400-50-1) -----------------------------------------------------------


def test_anemometer_uncertainties_match_measnet_round_robin():
    assert anemometer.class_uncertainty(2.7, [4.0, 16.0]) == pytest.approx([0.1091, 0.2026], abs=5e-5)
    cert = anemometer.certificate_uncertainty(
        [4.07, 6.13, 8.22, 10.15, 12.17, 14.09, 16.13, 15.12, 13.12, 11.03, 9.04, 7.06, 5.08],
        [0.13, 0.11, 0.11, 0.11, 0.12, 0.13, 0.15, 0.14, 0.13, 0.11, 0.11, 0.11, 0.12],
        [0.68, 0.75, 0.82, 0.83, 0.95, 0.88, 1.02, 0.98, 0.88, 0.87, 0.83, 0.83, 0.73],
        slope=0.04609,
    )
    assert cert["u_cal"].iloc[0] == pytest.approx(0.0669, abs=5e-5)
    at = anemometer.interpolate_uncertainty(cert["v_ref"], cert["u_cal"], [4.0, 10.0, 16.0])
    np.testing.assert_allclose(at, [0.0669, 0.0582, 0.0779], atol=5e-5)
    d, v = anemometer.calibration_drift((0.04612, 0.238), (0.04591, 0.208))
    assert (round(d, 4), round(v, 1)) == (0.0836, 12.0)
    assert anemometer.calibration_drift((0.04612, 0.238), (0.04591, 0.208), cap=0.05)[0] == 0.05


def test_post_calibration_limit_of_02_ms():
    """IEC 61400-50-1:2022, 11.3.3: largest difference 4 to 12 m/s, up to a maximum of 0.2 m/s."""
    pre, post = (0.0461, 0.24), (0.0475, 0.20)  # about 0.32 m/s apart at 12 m/s (0.317)
    d, v = anemometer.calibration_drift(pre, post)
    assert d == 0.2 and v == 12.0
    d_uncut, _ = anemometer.calibration_drift(pre, post, cap=None)
    assert d_uncut == pytest.approx(0.0014 * (12.0 - 0.24) / 0.0461 - 0.04, rel=1e-9)
    verdict = anemometer.postcal_verdict(pre, post)
    assert verdict["result"] == "EXCEEDS LIMIT"
    assert verdict["drift"] == pytest.approx(d_uncut) and verdict["u_postcal"] == 0.2
    ok = anemometer.postcal_verdict((0.04612, 0.238), (0.04591, 0.208))
    assert ok["result"] == "PASSED" and ok["u_postcal"] == pytest.approx(0.0836, abs=5e-5)


def test_insitu_option1_and_verdicts():
    rng = np.random.default_rng(2)
    vc1 = rng.uniform(4, 12, 500)
    vp1 = 1.02 * vc1 - 0.05 + rng.normal(0, 0.05, vc1.size)
    m, b, n = anemometer.insitu_regression(vc1, vp1)
    assert (m, b) == pytest.approx((1.02, -0.05), abs=0.01) and n == 500
    mb, bb, nb = anemometer.insitu_regression(vc1, vp1, basis="bins")
    assert nb == 8 and mb == pytest.approx(1.02, abs=0.01)
    vc2 = rng.uniform(4, 12, 500)
    vp2 = 1.02 * vc2 - 0.05 + 0.15 * (vc2 > 11)  # drift above 11 m/s
    res = anemometer.insitu_evaluate(vc2, vp2, m * vc2 + b)
    assert len(res) == 8 and res["enough_data"].all()
    assert res.loc[11.0, "delta"] > 0.1 and res.loc[5.0, "passed"]
    assert anemometer.insitu_verdict(res["delta"])["result"] == "PASSED WITH PENALTY"
    measnet = [0.057621, 0.0589, 0.047078, 0.043579, 0.032238, 0.058436, 0.073177, 0.111102]
    verdict = anemometer.insitu_verdict(measnet)
    assert verdict["result"] == "PASSED WITH PENALTY" and verdict["u_postcal"] == pytest.approx(0.111102)
    assert anemometer.insitu_verdict([0.05])["result"] == "PASSED"
    assert anemometer.insitu_verdict([0.05, 0.25])["result"] == "FAILED"
    with pytest.raises(ValueError):
        anemometer.insitu_regression(vc1, vp1, basis="foo")
    with pytest.raises(ValueError):
        anemometer.insitu_regression([5.0], [5.0])


def test_insitu_option2():
    rng = np.random.default_rng(3)
    vc = rng.uniform(1, 15, 4000)
    wd = rng.uniform(320, 350, vc.size)
    vp = np.where(wd < 330, 1.01, 1.03) * vc
    table = anemometer.insitu_bin_table(vc, vp, wd, sector_start=320.0)
    assert set(table.index.get_level_values(0)) == {0, 1, 2}
    est = anemometer.insitu_predict_bins(table, vc, wd, 320.0)
    ok = np.isfinite(est)
    np.testing.assert_allclose(est[ok], vp[ok], rtol=1e-9)
    single = table[table.index.get_level_values(1) == 2]  # one speed bin only: ratio
    est1 = anemometer.insitu_predict_bins(single, [9.0], [325.0], 320.0)
    assert est1[0] == pytest.approx(9.0 * 1.01)
    outside = anemometer.insitu_predict_bins(single, [9.0, 2.0], [300.0, 325.0], 320.0)
    assert np.isnan(outside).all()


# ---- site calibration -------------------------------------------------------------------------


def _sitecal_data(n=20_000, seed=4):
    rng = np.random.default_rng(seed)
    wd = rng.uniform(80, 148, n)
    alpha = rng.normal(0.1, 0.08, n)
    v_ref = rng.uniform(4, 16, n)
    factor = 1.0 + 0.002 * (wd - 80) / 10 + 0.1 * (alpha - 0.1)
    return v_ref, factor * v_ref, wd, alpha, factor


def test_site_calibration_matrix_and_checks():
    v_ref, v_tur, wd, alpha, factor = _sitecal_data()
    f, n, cells = sitecal.correction_matrix(v_ref, v_tur, wd, alpha, n_min=1)
    assert list(f.columns) == [80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0]
    assert f.loc[0.1, 100.0] == pytest.approx(1.0 + 0.002 * 2.5, abs=0.003)
    assert int(n.to_numpy()[np.isfinite(n.to_numpy())].sum()) == len(v_ref)
    f3, n3, _ = sitecal.correction_matrix(v_ref, v_tur, wd, alpha)  # default n_min=3 (IEC 61400-12-3)
    sparse = cells.loc[cells["n"] < 3]
    assert len(sparse) > 0, "test data must contain sparse cells"
    assert f3.notna().sum().sum() == f.notna().sum().sum() - len(sparse)
    assert np.nanmin(n3.to_numpy()) >= 3
    comp = sitecal.completeness(v_ref, wd)
    assert comp["complete"].all() and comp["n"].sum() == len(v_ref)
    pred = sitecal.apply_correction(f, v_ref, wd, alpha)
    assert np.nanmean(pred / v_tur) == pytest.approx(1.0, abs=2e-3)
    sc = sitecal.self_consistency(f, v_ref, v_tur, wd, alpha)
    assert (sc[("sccp", "mean")] - 1).abs().max() < 3e-3
    coc = sitecal.change_in_correction(f, v_ref, v_tur, wd, alpha)
    assert np.isnan(coc.loc[80.0, "sccp_lower"]) and np.isnan(coc.loc[140.0, "sccp_upper"])
    assert (coc["u_coc"] < 0.002).all() and (coc["u_coc"] > 0).all()


def test_site_calibration_direction_only_and_regression():
    rng = np.random.default_rng(5)
    wd = rng.uniform(0, 30, 3000)
    v_ref = rng.uniform(4, 16, wd.size)
    v_tur = np.where(wd < 10, 1.05, 0.97) * v_ref + np.where(wd >= 20, 0.2, 0.0)
    f, n, _ = sitecal.correction_matrix(v_ref, v_tur, wd)
    assert isinstance(f, pd.Series) and f.loc[0.0] == pytest.approx(1.05)
    pred = sitecal.apply_correction(f, v_ref, wd)
    np.testing.assert_allclose(pred[wd < 10], v_tur[wd < 10])
    reg = sitecal.regression_by_direction(v_ref, v_tur, wd)
    assert reg.loc[20.0, "slope"] == pytest.approx(0.97) and reg.loc[20.0, "offset"] == pytest.approx(0.2)
    assert reg.loc[0.0, "r2"] == pytest.approx(1.0)
    coc = sitecal.change_in_correction(f, v_ref, v_tur, wd)
    assert coc.loc[0.0, "u_coc"] == pytest.approx(abs(1 - 0.97 / 1.05) / (2 * np.sqrt(3)), rel=1e-6)
    assert np.isnan(sitecal.apply_correction(f, [5.0], [200.0])).all()
    assert sitecal.shear_exponent_pair(10.0 * 2**0.2, 10.0, 64.0, 32.0) == pytest.approx(0.2)
    assert sitecal.shear_bin([0.024, 0.026, -0.03]).tolist() == [0.0, 0.05, -0.05]


# ---- measurement sector and terrain (IEC 61400-12-5) ----------------------------------------

TURBINE = (699325.0, 4277555.0)
WME = (699602.0, 4277395.0)
NEIGHBOURS = pd.DataFrame(
    [
        (1, 697524, 4277657, 114),
        (2, 697800, 4277764, 114),
        (3, 698154, 4277881, 114),
        (4, 698448, 4277891, 114),
        (5, 696411, 4277518, 132),
        (6, 698942, 4277723, 132),
        (8, 699975, 4277297, 132),
        (9, 700270, 4277103, 132),
        (10, 700860, 4276786, 132),
        (11, 701259, 4277278, 132),
        (12, 701608, 4277118, 132),
        (13, 701930, 4276937, 132),
        (14, 702308, 4275919, 132),
    ],
    columns=["id", "x", "y", "diameter"],
).set_index("id")
OBSTACLES = pd.DataFrame([(15, 699332, 4277526, 6.5, 10.0)], columns=["id", "x", "y", "height", "width"]).set_index(
    "id"
)


def test_measurement_sector_matches_measnet_round_robin():
    res = site.measurement_sector(
        TURBINE, WME, diameter=132.0, hub_height=84.0, neighbours=NEIGHBOURS, obstacles=OBSTACLES
    )
    assert [tuple(round(a, 1) for a in s) for s in res["preliminary"]] == [(337.4, 70.4), (139.1, 257.1)]
    assert [tuple(round(a, 1) for a in s) for s in res["final"]] == [(337.4, 70.4), (196.8, 257.1)]
    wt = res["turbines"].set_index(["source", "affected"])
    assert wt.loc[(6, "turbine"), "width"] == pytest.approx(66.16, abs=0.01)
    assert wt.loc[(5, "wme"), "width"] == 0.0
    ob = res["obstacles"].set_index("affected")
    assert ob.loc["turbine", "de"] == pytest.approx(7.88, abs=0.005)
    assert ob.loc["turbine", "start"] == pytest.approx(136.07, abs=0.01) and ob.loc["turbine", "end"] == pytest.approx(
        196.79, abs=0.01
    )
    assert ob.loc["wme", "relevant"] and ob.loc["wme", "width"] == 0.0  # relevant, but L/De > 20


def test_obstacle_relevance_zones_and_sector_helpers():
    prelim = [(337.4, 70.4)]
    t, dist = (0.0, 0.0), 300.0
    assert site.obstacle_relevance(t, (0.0, 700.0), 20.0, dist, 84, 132, prelim)[0]  # [2L, 4L), inside
    assert not site.obstacle_relevance(t, (0.0, 700.0), 5.0, dist, 84, 132, prelim)[0]
    assert not site.obstacle_relevance(t, (0.0, -700.0), 50.0, dist, 84, 132, prelim)[0]  # outside the sector
    assert site.obstacle_relevance(t, (0.0, 1500.0), 20.0, dist, 84, 132, prelim)[1].startswith("[4L, 8L)")
    assert site.obstacle_relevance(t, (0.0, 3000.0), 30.0, dist, 84, 132, prelim)[1].startswith("[8L, 16L)")
    assert not site.obstacle_relevance(t, (0.0, 6000.0), 99.0, dist, 84, 132, prelim)[0]
    assert site.excluded_to_valid([]) == [(0.0, 360.0)]
    assert site.excluded_to_valid([(350.0, 10.0), (5.0, 20.0)]) == [(20.0, 350.0)]
    assert site.disturbed_width(25.0) == 0.0
    assert site.disturbed_width(2.0) == pytest.approx(1.3 * np.degrees(np.arctan(1.4)) + 10)


def _dtm(fun, spacing=30.0, extent=6000.0):
    g = np.arange(-extent, extent + spacing, spacing)
    xx, yy = np.meshgrid(g, g)
    return xx.ravel(), yy.ravel(), fun(xx, yy).ravel()


def test_terrain_assessment():
    x, y, z = _dtm(lambda xx, yy: 100 + 0.02 * xx)  # 2 % plane
    table, verdict = site.terrain_assessment(x, y, z, (0.0, 0.0), 100.0, 300.0, (340.0, 60.0), 84.0, 132.0)
    assert verdict == "Flat"
    planes = table["method"] == "plane"
    np.testing.assert_allclose(table.loc[planes, "slope"], 2.0, atol=1e-6)
    # steepest line inside [340, 60): the plane falls along x, so the steepest line is at 60 deg
    assert table.loc[4, "slope"] == pytest.approx(2.0 * np.sin(np.radians(60.0)), abs=0.01)
    assert table.loc[0, "variation"] == pytest.approx(0.0, abs=1e-6)
    hill = lambda xx, yy: 100 + 0.02 * xx + 30 * np.exp(-((xx - 400) ** 2 + (yy - 300) ** 2) / 200.0**2)  # noqa: E731
    x, y, z = _dtm(hill)
    table, verdict = site.terrain_assessment(x, y, z, (0.0, 0.0), 100.0, 300.0, (340.0, 60.0), 84.0, 132.0)
    assert verdict == "Complex" and not table.loc[0, "variation_ok"]
    cell, _ = site.terrain_assessment(
        x, y, z, (0.0, 0.0), 100.0, 300.0, (340.0, 60.0), 84.0, 132.0, zone_edge="cell", grid_spacing=30.0
    )
    assert (cell["points"] >= table["points"]).all()
    with pytest.raises(ValueError):
        site.terrain_assessment(x, y, z, (0.0, 0.0), 100.0, 300.0, (340.0, 60.0), 84.0, 132.0, zone_edge="cell")
    with pytest.raises(ValueError):
        site.terrain_assessment(x, y, z, (0.0, 0.0), 100.0, 300.0, (340.0, 60.0), 84.0, 132.0, zone_edge="foo")


def test_elevation_at():
    x, y, z = _dtm(lambda xx, yy: 0.1 * xx + 0.2 * yy, extent=90.0)
    assert site.elevation_at(x, y, z, 30.0, 60.0) == pytest.approx(15.0)
    assert site.elevation_at(x, y, z, 15.0, 15.0) == pytest.approx(4.5)  # bilinear, exact on a plane
    keep = np.arange(x.size) % 3 != 0  # irregular point set: inverse distance
    assert 0.0 < site.elevation_at(x[keep], y[keep], z[keep], 1.0, 1.0) < 15.0


# ---- filters --------------------------------------------------------------------------------


def test_serial_filter_counts_each_record_once():
    df = pd.DataFrame(
        {"wd": [255.0, 300.0, 260.0, 270.0, np.nan], "status": [1, 1, 0, 1, 1], "vmin": [1.0, 0.0, 0.0, 0.0, 1.0]}
    )
    kept, report = filters.serial_filter(
        df,
        [
            ("sector", lambda d: vm.in_sector(d["wd"], 250, 290)),
            ("status", df["status"] == 1),
            ("min speed 0", lambda d: d["vmin"] > 0),
        ],
    )
    assert report["rejected"].tolist() == [0, 2, 1, 1]
    assert report["remaining"].tolist() == [5, 3, 2, 1]
    assert kept.index.tolist() == [0]
    assert filters.within(pd.Series([599, 600, 601, np.nan]), 599, 600).tolist() == [True, True, False, False]
    assert filters.within([1.0, 2.0], 1.0, 2.0, closed="left").tolist() == [True, False]
    with pytest.raises(ValueError):
        filters.within([1.0], 0, 1, closed="foo")
