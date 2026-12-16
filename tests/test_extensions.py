"""Tests for the extensions: coverage, momm, time shifts, merging, sensors, corrections,
frequency tables, TI and shear per sector, log law, height corrections, overview, MCP.

Synthetic data only.
"""

import numpy as np
import pandas as pd
import pytest

import ventometrics as vm
from ventometrics import mcp, sensors, synthetic, timeseries
from ventometrics._utils import period_mask

IDX = pd.date_range("2025-01-01", "2025-03-31 23:50", freq="10min")


@pytest.fixture
def ws():
    return synthetic.weibull_series(IDX, 8.0, 2.0, seed=1)


# resample with minimum coverage, availability --------------------------------------


def test_min_coverage_masks_poor_months(ws):
    ws = ws.copy()
    ws[(ws.index.month == 2) & (ws.index.day <= 14)] = np.nan
    plain = vm.resample(ws, "mean")
    masked = vm.resample(ws, "mean", min_coverage=0.8)
    assert np.isfinite(plain.iloc[1]) and np.isnan(masked.iloc[1])
    assert masked.iloc[0] == pytest.approx(plain.iloc[0])


def test_partial_first_month_counts_against_full_month(ws):
    part = ws[ws.index >= "2025-01-16"]
    avail = vm.availability(part)
    assert avail.iloc[0] == pytest.approx(16 / 31)
    assert np.isnan(vm.resample(part, "mean", min_coverage=0.8).iloc[0])


def test_resample_dict_of_stats_and_errors():
    d = synthetic.direction_series(IDX, 350.0, 10.0, seed=2)
    df = pd.DataFrame({"ws": 8.0, "wd": d})
    out = vm.resample(df, {"ws": "mean", "wd": "mean_dir"}, "1D", min_coverage=0.9)
    assert list(out.columns) == ["ws", "wd"]
    assert np.allclose(vm.direction_difference(out["wd"], 350.0), 0.0, atol=4.0)
    with pytest.raises(ValueError):
        vm.resample(df, {"ws": "mean"}, "1D")
    with pytest.raises(TypeError):
        vm.resample(df["ws"], {"ws": "mean"}, "1D")
    with pytest.raises(ValueError):
        vm.resample(df, "mean", min_coverage=1.5)


def test_momm_removes_seasonal_bias():
    idx = pd.date_range("2024-01-01", "2025-06-30 23:00", freq="1h")
    values = pd.Series(idx.month.astype(float), index=idx)
    days = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    expected = np.sum(np.arange(1, 13) * days) / days.sum()
    assert vm.momm(values) == pytest.approx(expected)
    assert vm.momm(values, weight_by_days=False) == pytest.approx(6.5)
    assert values.mean() < expected  # the plain mean is biased towards the first half year
    frame = vm.momm(pd.DataFrame({"a": values, "b": 2 * values}))
    assert frame["b"] == pytest.approx(2 * expected)
    assert np.isnan(vm.momm(values[values.index.month != 7]))


# time shifts, merging, periods -----------------------------------------------------------


def test_offset_timestamps_whole_and_period(ws):
    shifted = vm.offset_timestamps(ws, "1h")
    assert shifted.index[0] == ws.index[0] + pd.Timedelta("1h")
    assert shifted.iloc[0] == ws.iloc[0]
    with pytest.raises(ValueError):
        vm.offset_timestamps(ws, "10min", periods=("2025-02-01", "2025-02-02"))
    small = ws.iloc[::6]  # hourly
    part = vm.offset_timestamps(small, "10min", periods=("2025-02-01", "2025-02-02"))
    assert part.loc["2025-02-01 00:10"] == small.loc["2025-02-01 00:00"]
    assert part.loc["2025-01-31 23:00"] == small.loc["2025-01-31 23:00"]
    assert ws.index[0] == IDX[0]  # input unchanged


def test_period_mask_variants():
    idx = pd.date_range("2025-01-01", periods=5, freq="D", tz="UTC")
    assert period_mask(idx, ("2025-01-02", "2025-01-04")).tolist() == [False, True, True, False, False]
    assert period_mask(idx, [(None, "2025-01-02"), ("2025-01-05", None)]).tolist() == [True, False, False, False, True]
    assert period_mask(idx).all()
    with pytest.raises(ValueError):
        period_mask(idx, [("2025-01-01",)])
    with pytest.raises(TypeError):
        period_mask(pd.RangeIndex(3), ("a", "b"))


def test_merge_by_period():
    mast = synthetic.weibull_series(IDX, 8.0, 2.0, seed=1, name="ws_mast")
    hourly_idx = pd.date_range("2025-01-15", "2025-05-01", freq="1h")
    era = pd.Series(np.arange(len(hourly_idx), dtype=float), index=hourly_idx, name="ws_era")
    merged = vm.merge_by_period(mast, era, "1D", min_coverage_1=0.9)
    assert list(merged.columns) == ["ws_mast", "ws_era"]
    assert merged.index.min() >= pd.Timestamp("2025-01-15")
    assert merged.index.max() <= pd.Timestamp("2025-04-01")
    with pytest.raises(ValueError):
        vm.merge_by_period(mast, mast, "1D")
    with pytest.raises(ValueError):
        vm.merge_by_period(mast.rename(None), era, "1D")


# sensors -------------------------------------------------------------------------------


def _two_booms(n=40_000, seed=3):
    rng = np.random.default_rng(seed)
    d = rng.uniform(0, 360, n)
    v1 = 4.0 + rng.weibull(2.0, n) * 8.0
    v2 = 1.02 * v1
    shadow_2 = sensors.in_shadow(d, boom_direction=90.0)  # boom 2 points east, shadow from the west
    shadow_1 = sensors.in_shadow(d, boom_direction=270.0)
    v2 = np.where(shadow_2, 0.8 * v1, v2)
    v1 = np.where(shadow_1, 0.8 * v2 / 1.02, v1)
    return v1, v2, d


def test_sector_ratio_shows_shadow_and_calibration():
    v1, v2, d = _two_booms()
    sr = vm.sector_ratio(v1, v2, d, n_sectors=36)
    assert sr.loc[0.0, "ratio_mean"] == pytest.approx(1.02, abs=1e-9)
    assert sr.loc[270.0, "ratio_mean"] == pytest.approx(0.8, abs=1e-9)
    assert sr.loc[90.0, "ratio_mean"] > 1.2
    assert sr["count"].sum() == len(d)
    empty = vm.sector_ratio(v1, v2, d, n_sectors=36, min_speed=1000)
    assert (empty["count"] == 0).all() and empty["ratio_mean"].isna().all()


def test_selective_average_cases():
    v1 = pd.Series([10.0, 10.0, 10.0, np.nan, 10.0])
    v2 = pd.Series([12.0, 12.0, 12.0, 12.0, np.nan])
    d = pd.Series([0.0, 270.0, 90.0, 270.0, 90.0])
    out = vm.selective_average(v1, v2, d, boom_dir_1=270.0, boom_dir_2=90.0)
    # north: both free -> mean; west wind: sensor 2 (boom east) shadowed -> v1; east wind: v2;
    # missing values: the other one, even if it is shadowed
    assert out.tolist() == pytest.approx([11.0, 10.0, 12.0, 12.0, 10.0])
    both = vm.selective_average([10.0], [12.0], [90.0], boom_dir_1=270.0, boom_dir_2=275.0)
    assert both.tolist() == pytest.approx([11.0])
    assert timeseries.combine_by_direction is sensors.combine_by_direction


# corrections ---------------------------------------------------------------------------


def test_recalibrate_reference_and_inverse(ws):
    raw = np.array([0.0, 5.0, 20.0])
    logged = 0.765 * raw + 0.35
    np.testing.assert_allclose(vm.recalibrate(logged, 0.765, 0.35, 0.77, 0.30), 0.77 * raw + 0.30)
    back = vm.recalibrate(vm.recalibrate(ws, 0.765, 0.35, 0.77, 0.3), 0.77, 0.3, 0.765, 0.35)
    pd.testing.assert_series_equal(back, ws, check_exact=False, rtol=1e-12)
    with pytest.raises(ValueError):
        vm.recalibrate(ws, 0.0, 0.3, 0.77, 0.3)


def test_corrections_only_in_periods(ws):
    out = vm.recalibrate(ws, 0.765, 0.35, 0.77, 0.30, periods=[("2025-02-01", "2025-03-01")])
    inside = out.index.month == 2
    assert (out[~inside] == ws[~inside]).all()
    assert not np.allclose(out[inside], ws[inside])
    df = pd.DataFrame({"a": ws, "b": ws})
    scaled = vm.apply_linear(df, 2.0, 1.0, periods=(None, "2025-01-02"))
    assert (scaled.loc["2025-01-01"] == 2 * df.loc["2025-01-01"] + 1).all().all()
    assert (scaled.loc["2025-01-02":] == df.loc["2025-01-02":]).all().all()
    with pytest.raises(TypeError):
        vm.apply_linear([1.0, 2.0], 2.0, periods=("2025", None))


def test_offset_direction_wraps_and_keeps_nan():
    d = pd.Series([350.0, 10.0, np.nan], index=pd.date_range("2025", periods=3, freq="h"))
    out = vm.offset_direction(d, 20.0)
    assert out.iloc[:2].tolist() == [10.0, 30.0] and np.isnan(out.iloc[2])
    only_first = vm.offset_direction(d, -20.0, periods=(None, "2025-01-01 00:30"))
    assert only_first.iloc[:2].tolist() == [330.0, 10.0]


# direction helpers ---------------------------------------------------------------------


def test_in_sector_and_sector_statistics():
    assert vm.in_sector([0.0, 90.0, np.nan], 0.0, 0.0).tolist() == [True, True, False]
    assert vm.in_sector(pd.Series([100.0, 200.0]), 90.0, 180.0).tolist() == [True, False]
    d = np.array([0.0, 0.0, 90.0, 180.0, np.nan])
    v = pd.DataFrame({"ws": [4.0, 6.0, 8.0, 10.0, 99.0], "ti": [0.1, 0.1, 0.2, 0.3, 0.9]})
    st = vm.sector_statistics(v, d, n_sectors=4)
    assert st.loc[0.0, "ws"] == pytest.approx(5.0)
    assert st.loc[270.0, "count"] == 0 and np.isnan(st.loc[270.0, "ws"])
    assert st["frequency"].sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        vm.sector_statistics(v, d[:3])


# frequency table, Weibull per sector -----------------------------------------------------


def test_frequency_table_consistency():
    rng = np.random.default_rng(4)
    v = rng.weibull(2.0, 20_000) * 8.0
    d = rng.uniform(0, 360, v.size)
    table = vm.frequency_table(v, d, n_sectors=12)
    assert table.to_numpy().sum() == pytest.approx(1.0)
    np.testing.assert_allclose(table.sum(axis=1).to_numpy(), vm.speed_histogram(v).to_numpy(), atol=1e-12)
    per_sector = vm.frequency_table(v, d, normalize="sector")
    np.testing.assert_allclose(per_sector.sum(axis=0).to_numpy(), 1.0)
    counts = vm.frequency_table(v, d, max_speed=10.0, normalize=None)
    assert counts.to_numpy().sum() == v.size  # speeds above 10.5 m/s land in the last bin
    assert counts.index[-1] == 10.0
    with pytest.raises(ValueError):
        vm.frequency_table(v, d, normalize="x")
    with pytest.raises(ValueError):
        vm.frequency_table([np.nan], [np.nan])
    with pytest.raises(ValueError):
        vm.frequency_table(v, d[:10])


def test_weibull_by_sector_recovers_sector_climates():
    rng = np.random.default_rng(5)
    d = rng.choice([0.0, 180.0], size=60_000, p=[0.7, 0.3])
    v = np.where(d == 0.0, 9.0, 6.0) * rng.weibull(2.2, d.size)
    out = vm.weibull_by_sector(v, d, n_sectors=4)
    assert out.loc[0.0, "frequency"] == pytest.approx(0.7, abs=0.01)
    assert out.loc[0.0, "A"] == pytest.approx(9.0, rel=0.02)
    assert out.loc[180.0, "A"] == pytest.approx(6.0, rel=0.02)
    assert out.loc[90.0, "count"] == 0 and np.isnan(out.loc[90.0, "A"])


# turbulence ------------------------------------------------------------------------------


def test_ti_by_sector_and_month_hour():
    rng = np.random.default_rng(6)
    n = 30_000
    d = rng.uniform(0, 360, n)
    v = rng.uniform(2, 20, n)
    ti_true = np.where(d < 180, 0.10, 0.15)
    s = ti_true * v
    out = vm.ti_by_sector(v, s, d, n_sectors=4, min_speed=3.0)
    assert out.loc[90.0, "ti_mean"] == pytest.approx(0.10)
    assert out.loc[270.0, "ti_p90"] == pytest.approx(0.15)
    ref = (v >= 14.5) & (v < 15.5) & (d >= 45) & (d < 135)
    expected = (s[ref].mean() + 1.28 * s[ref].std(ddof=1)) / 15.0
    assert out.loc[90.0, "ti_representative"] == pytest.approx(expected)
    assert out.loc[90.0, "count_ref"] == ref.sum()

    idx = pd.date_range("2025-01-01", periods=24 * 59, freq="1h")
    vs = pd.Series(10.0, index=idx)
    ss = pd.Series(np.where(idx.hour < 12, 1.0, 2.0), index=idx)
    table = vm.ti_month_hour(vs, ss)
    assert table.shape == (2, 24)
    assert table.loc[1, 0] == pytest.approx(0.1) and table.loc[1, 23] == pytest.approx(0.2)


# shear -----------------------------------------------------------------------------------

HEIGHTS = np.array([40.0, 60.0, 80.0, 100.0])


def test_roughness_length_recovers_log_profile():
    ustar_k = np.linspace(1.0, 2.0, 50)[:, None]
    arr = ustar_k * np.log(HEIGHTS / 0.05)
    for method in ("mean", "pooled"):
        assert vm.roughness_length(arr, HEIGHTS, method) == pytest.approx(0.05, rel=1e-9)
    per_row = vm.roughness_length(pd.DataFrame(arr), HEIGHTS, "timeseries")
    np.testing.assert_allclose(per_row, 0.05, rtol=1e-9)
    assert np.isnan(vm.roughness_length(arr[:, ::-1], HEIGHTS, "mean"))  # speed falls with height
    v40 = arr[:, 0]
    np.testing.assert_allclose(vm.extrapolate_log(v40, 40.0, 100.0, 0.05), arr[:, 3])
    with pytest.raises(ValueError):
        vm.roughness_length(arr, HEIGHTS, "foo")


def test_shear_by_sector_and_time_of_day():
    idx = pd.date_range("2025-01-01", periods=24 * 90, freq="1h")
    rng = np.random.default_rng(7)
    d = rng.uniform(0, 360, len(idx))
    north = vm.in_sector(d, 270.0, 90.0)  # sector 0 of 2
    alpha = np.where(north, 0.1, 0.3) + np.where(idx.hour < 12, 0.0, 0.05)
    v100 = 5.0 + rng.uniform(0, 10, len(idx))
    df = pd.DataFrame({h: v100 * (h / 100.0) ** alpha for h in HEIGHTS}, index=idx)
    by_sector = vm.shear_by_sector(df[d < 360], HEIGHTS, d, n_sectors=2)
    assert by_sector.loc[0.0, "alpha"] == pytest.approx(0.125, abs=0.02)
    assert by_sector.loc[180.0, "alpha"] == pytest.approx(0.325, abs=0.02)
    assert by_sector["count"].sum() == len(idx)
    flat = pd.DataFrame({h: v100 * (h / 100.0) ** 0.2 for h in HEIGHTS}, index=idx)
    np.testing.assert_allclose(vm.shear_by_sector(flat, HEIGHTS, d, n_sectors=4)["alpha"], 0.2)
    z0 = vm.shear_by_sector(flat, HEIGHTS, d, n_sectors=4, law="log")
    assert (z0["z0"] > 0).all()
    tod = vm.shear_by_time_of_day(flat, HEIGHTS)
    np.testing.assert_allclose(tod, 0.2)
    day = pd.DataFrame({h: v100 * (h / 100.0) ** np.where(idx.hour < 12, 0.1, 0.3) for h in HEIGHTS}, index=idx)
    tod_day = vm.shear_by_time_of_day(day, HEIGHTS)
    assert tod_day[3] == pytest.approx(0.1) and tod_day[15] == pytest.approx(0.3)
    table = vm.shear_by_time_of_day(day, HEIGHTS, by_month=True)
    assert table.shape == (12, 24) and table.loc[1, 15] == pytest.approx(0.3) and np.isnan(table.loc[6, 0])
    with pytest.raises(ValueError):
        vm.shear_by_sector(flat, HEIGHTS, d, law="foo")
    with pytest.raises(ValueError):
        vm.shear_by_sector(flat, HEIGHTS, d[:5])
    with pytest.raises(TypeError):
        vm.shear_by_time_of_day(flat.reset_index(drop=True), HEIGHTS)
    with pytest.raises(ValueError):
        vm.shear_exponent(flat, [0.0, 60.0, 80.0, 100.0])


# density at height -------------------------------------------------------------------------


def test_height_corrections_against_standard_atmosphere():
    assert vm.temperature_at_height(15.0, 0.0, 1000.0) == pytest.approx(8.5)
    # ICAO standard atmosphere at 1000 m: 898.75 hPa, 1.1117 kg/m³
    assert vm.pressure_at_height(1013.25, 15.0, 0.0, 1000.0, lapse_rate=-0.0065) == pytest.approx(898.75, abs=0.05)
    assert vm.density_at_height(1.225, 15.0, 0.0, 1000.0) == pytest.approx(1.1117, abs=2e-4)
    iso = vm.density_at_height(1.2, 10.0, 2.0, 120.0, lapse_rate=0.0)
    assert iso / 1.2 == pytest.approx(vm.pressure_at_height(1000.0, 10.0, 2.0, 120.0) / 1000.0)


def test_density_at_height_consistent_with_gas_law():
    t1, p1, h1, h2, lapse = 8.0, 990.0, 2.0, 150.0, -0.008
    rho1 = vm.air_density(t1, p1)
    t2 = vm.temperature_at_height(t1, h1, h2, lapse)
    p2 = vm.pressure_at_height(p1, t1, h1, h2, lapse_rate=lapse)
    assert vm.density_at_height(rho1, t1, h1, h2, lapse) == pytest.approx(vm.air_density(t2, p2), rel=1e-12)


# overview ----------------------------------------------------------------------------------


def test_basic_stats():
    df = pd.DataFrame({"ws": [4.0, 6.0, np.nan], "wd": [350.0, 10.0, np.nan]})
    out = vm.basic_stats(df, direction_columns=["wd"])
    assert out.loc["ws"].to_dict() == pytest.approx(
        {"count": 2, "missing": 1, "mean": 5.0, "std": np.sqrt(2), "min": 4.0, "median": 5.0, "max": 6.0}
    )
    assert abs(vm.direction_difference(out.loc["wd", "mean"], 0.0)) < 1e-9
    assert np.isnan(out.loc["wd", "min"])
    empty = vm.basic_stats(pd.Series([np.nan], name="x"))
    assert empty.loc["x", "count"] == 0 and np.isnan(empty.loc["x", "mean"])
    with pytest.raises(ValueError):
        vm.basic_stats(df, direction_columns=["foo"])


# long term correlation -----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["ols", "orthogonal", "variance_ratio", "speed_sort"])
def test_methods_recover_an_exact_line(method):
    x = np.random.default_rng(8).uniform(2, 15, 500)
    rel = mcp.fit_linear(x, 1.1 * x + 0.3, method)
    assert (rel.slope, rel.offset) == pytest.approx((1.1, 0.3))
    assert rel.r2 == pytest.approx(1.0) and rel.n == 500


def test_speed_ratio_and_min_speed():
    x = np.array([2.0, 4.0, 6.0, 8.0])
    rel = mcp.fit_linear(x, 1.2 * x, "speed_ratio")
    assert (rel.slope, rel.offset) == pytest.approx((1.2, 0.0))
    assert mcp.fit_linear(x, 1.2 * x, "ols", min_speed=3.0).n == 3


def test_orthogonal_is_not_attenuated_by_noise_in_the_reference():
    rng = np.random.default_rng(9)
    truth = rng.uniform(3, 15, 50_000)
    x = truth + rng.normal(0, 1.5, truth.size)
    y = 1.1 * truth + rng.normal(0, 1.5 * 1.1, truth.size)
    # with equal relative noise the orthogonal fit on scaled data is unbiased, OLS is flattened
    ols = mcp.fit_linear(x, y, "ols")
    vr = mcp.fit_linear(x, y, "variance_ratio")
    assert ols.slope < 1.05
    assert vr.slope == pytest.approx(1.1, rel=0.01)


def test_variance_ratio_keeps_target_variance_and_speed_sort_the_distribution():
    rng = np.random.default_rng(10)
    x = rng.weibull(2.0, 20_000) * 7.0
    y = 1.15 * x + rng.normal(0, 1.0, x.size)
    vr = mcp.fit_linear(x, y, "variance_ratio")
    assert np.std(vr.slope * x + vr.offset) == pytest.approx(np.std(y), rel=1e-9)
    ss = mcp.fit_linear(x, y, "speed_sort")
    pred = np.sort(ss.slope * x + ss.offset)
    assert np.quantile(pred, 0.9) == pytest.approx(np.quantile(y, 0.9), rel=0.02)


def test_fit_errors():
    with pytest.raises(ValueError):
        mcp.fit_linear([1.0, 2.0], [1.0, 2.0], "foo")
    with pytest.raises(ValueError):
        mcp.fit_linear([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        mcp.fit_linear([1.0, 2.0, 3.0], [1.0, 2.0])
    assert np.isnan(mcp.fit_linear([1.0, 2.0, 3.0], [5.0, 5.0, 5.0], "orthogonal").slope)
    assert mcp.LinearRelation(1.0, -5.0, "ols", 3, 1.0).predict([2.0, 10.0]).tolist() == [0.0, 5.0]


def test_fit_multiple():
    rng = np.random.default_rng(11)
    refs = pd.DataFrame({"a": rng.uniform(2, 12, 500), "b": rng.uniform(2, 12, 500)})
    target = 0.6 * refs["a"] + 0.5 * refs["b"] + 0.2
    rel = mcp.fit_multiple(refs, target, min_speed=0.5)
    assert rel.coefficients.to_dict() == pytest.approx({"a": 0.6, "b": 0.5})
    assert rel.intercept == pytest.approx(0.2) and rel.r2 == pytest.approx(1.0)
    pd.testing.assert_series_equal(rel.predict(refs), target, check_names=False)
    with pytest.raises(ValueError):
        rel.predict(refs[["a"]])
    with pytest.raises(ValueError):
        mcp.fit_multiple(refs.iloc[:3], target.iloc[:3])


def _mcp_data():
    rng = np.random.default_rng(12)
    idx = pd.date_range("2015-01-01", "2025-12-31 23:00", freq="1h")
    ref = pd.Series(2.0 + rng.weibull(2.0, len(idx)) * 7.0, index=idx, name="ref")
    ref_dir = pd.Series(rng.uniform(0, 360, len(idx)), index=idx, name="ref_dir")
    slope = np.where(vm.sector_index(ref_dir.to_numpy(), 4) <= 1, 1.2, 0.9)
    target = (slope * ref + 0.5).where(idx >= "2025-01-01").rename("target")
    target_dir = ((ref_dir + 10.0) % 360.0).where(target.notna())
    return ref, ref_dir, target, target_dir


def test_correlate_per_sector_with_veer_and_synthesize():
    ref, ref_dir, target, target_dir = _mcp_data()
    model = mcp.correlate(ref, target, "ols", ref_dir=ref_dir, target_dir=target_dir, n_sectors=4)
    assert model.sectors.loc[90.0, "slope"] == pytest.approx(1.2)
    assert model.sectors.loc[270.0, "slope"] == pytest.approx(0.9)
    assert model.sectors.loc[0.0, "slope"] == pytest.approx(1.2)
    np.testing.assert_allclose(model.sectors["veer"], 10.0, atol=1e-6)
    assert not model.sectors["fallback"].any()
    long_term = mcp.synthesize(model, ref, ref_dir)
    expected = np.where(vm.sector_index(ref_dir.to_numpy(), 4) <= 1, 1.2, 0.9) * ref + 0.5
    np.testing.assert_allclose(long_term[ref_dir.index.year < 2025], expected[ref_dir.index.year < 2025])
    direction = model.predict_direction(ref_dir)
    np.testing.assert_allclose(vm.direction_difference(direction, ref_dir), 10.0, atol=1e-6)
    filled = mcp.synthesize(model, ref, ref_dir, target=target)
    pd.testing.assert_series_equal(filled[target.notna()], target.dropna(), check_names=False)


def test_correlate_with_averaging_fallback_and_errors():
    ref, ref_dir, target, _ = _mcp_data()
    daily = mcp.correlate(ref, target, "orthogonal", period="1D", min_coverage=0.9)
    assert daily.overall.n == 365 and daily.sectors is None
    assert len(daily.predict(ref)) == len(pd.date_range("2015-01-01", "2025-12-31", freq="D"))
    fallback = mcp.correlate(ref, target, ref_dir=ref_dir, n_sectors=4, min_pairs=10**6)
    assert fallback.sectors["fallback"].all()
    assert (fallback.sectors["slope"] == fallback.overall.slope).all()
    with pytest.raises(ValueError):
        fallback.predict(ref)
    with pytest.raises(ValueError):
        fallback.predict_direction(ref_dir)
    with pytest.raises(ValueError):
        mcp.correlate(ref, target, n_sectors=4)
    with pytest.raises(ValueError):
        mcp.correlate(ref, target, "foo")
    sector_daily = mcp.correlate(ref, target, period="1D", ref_dir=ref_dir, target_dir=ref_dir, n_sectors=4)
    assert sector_daily.predict(ref, ref_dir).notna().sum() > 3000
    assert sector_daily.predict_direction(ref_dir).notna().sum() > 3000
