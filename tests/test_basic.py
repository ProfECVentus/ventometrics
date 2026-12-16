"""Tests with synthetic data only."""

import numpy as np
import pandas as pd
import pytest

import ventometrics as vm
from ventometrics import binning, ppm, synthetic, timeseries


@pytest.fixture
def index():
    return pd.date_range("2025-01-01", "2025-03-31 23:50", freq="10min")


# direction -------------------------------------------------------------------------


def test_mean_direction_wraps_through_north():
    assert abs(vm.direction_difference(vm.mean_direction([350.0, 10.0]), 0.0)) < 1e-9


def test_mean_direction_speed_weighted():
    assert vm.mean_direction([0.0, 90.0], wspd=[1.0, 1e-9]) == pytest.approx(0.0, abs=1e-6)


def test_std_direction_constant_is_zero_and_ignores_nan():
    assert vm.std_direction(np.array([45.0, 45.0, np.nan])) == pytest.approx(0.0, abs=1e-6)


def test_std_direction_matches_spread(index):
    d = synthetic.direction_series(index, mean_dir=0.0, spread_deg=10.0, seed=3)
    assert vm.std_direction(d) == pytest.approx(10.0, rel=0.05)


def test_std_direction_dataframe_returns_series(index):
    df = pd.DataFrame({"a": synthetic.direction_series(index, 90, 5, seed=1), "b": 180.0})
    out = vm.std_direction(df)
    assert list(out.index) == ["a", "b"] and out["b"] == pytest.approx(0.0, abs=1e-6)


def test_sector_index():
    assert vm.sector_index([0.0, 14.9, 15.0, 359.0, 180.0], 12).tolist() == [0, 0, 1, 0, 6]


# distribution ----------------------------------------------------------------------


@pytest.mark.parametrize("method", ["wasp", "ls", "mle", "MLE"])
def test_weibull_recovers_parameters(method):
    v = np.random.default_rng(7).weibull(2.2, 50_000) * 8.5
    fit = vm.weibull_fit(v, method=method)
    assert fit.A == pytest.approx(8.5, rel=0.02)
    assert fit.k == pytest.approx(2.2, rel=0.03)


def test_weibull_dataframe_and_properties():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"h100": rng.weibull(2.0, 20_000) * 8.0, "h80": rng.weibull(2.0, 20_000) * 7.0})
    out = vm.weibull_fit(df)
    assert list(out.columns) == ["A", "k", "mean"] and list(out.index) == ["h100", "h80"]
    fit = vm.WeibullFit(8.0, 2.0)
    assert fit.mean == pytest.approx(8.0 * 0.886227, rel=1e-5)
    assert fit.cdf(1e9) == pytest.approx(1.0)


def test_weibull_bad_method():
    with pytest.raises(ValueError):
        vm.weibull_fit([1.0, 2.0, 3.0], method="foo")


def test_histogram_sums_to_one(index):
    v = synthetic.weibull_series(index, 8, 2, seed=1)
    h = vm.speed_histogram(v)
    assert isinstance(h, pd.Series) and h.sum() == pytest.approx(1.0)
    assert h.index[0] == 0.0


def test_power_density_matches_weibull():
    v = np.random.default_rng(5).weibull(2.0, 200_000) * 8.0
    assert vm.power_density(v) == pytest.approx(vm.WeibullFit(8.0, 2.0).power_density(), rel=0.02)


# shear ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["mean", "pooled"])
def test_shear_recovers_alpha(method, index):
    v100 = synthetic.weibull_series(index, 8, 2, seed=4) + 0.5
    df = pd.DataFrame({h: v100 * (h / 100.0) ** 0.2 for h in (60.0, 80.0, 100.0)})
    assert vm.shear_exponent(df, [60, 80, 100], method=method) == pytest.approx(0.2, abs=1e-9)


def test_shear_timeseries_handles_invalid_rows():
    df = pd.DataFrame({"a": [5.0, np.nan, 0.0], "b": [5.0 * 2**0.2, 6.0, 4.0]})
    alpha = vm.shear_exponent(df, [50, 100], method="timeseries")
    assert alpha.iloc[0] == pytest.approx(0.2) and alpha.iloc[1:].isna().all()


def test_shear_wrong_heights():
    with pytest.raises(ValueError):
        vm.shear_exponent(np.ones((3, 2)), [10, 20, 30])


# density -------------------------------------------------------------------------


def test_air_density_standard_atmosphere():
    assert vm.air_density(15.0, 1013.25) == pytest.approx(1.225, abs=1e-4)
    assert vm.air_density(15.0, 1013.25, 80.0) < vm.air_density(15.0, 1013.25)


def test_pressure_at_height():
    p = vm.pressure_at_height(1000.0, 10.0, 2.0, 102.0)
    assert 987.0 < p < 989.0


# turbulence ----------------------------------------------------------------------


def test_turbulence():
    v = pd.Series([0.5, 5.0, 10.0])
    ti = vm.turbulence_intensity(v, pd.Series([0.1, 0.5, 1.0]), min_speed=1.0)
    assert np.isnan(ti.iloc[0]) and ti.iloc[1] == pytest.approx(0.1)
    table = vm.ti_by_speed_bin([10.0, 10.2, 9.8], [1.0, 1.2, 0.8])
    assert table.loc[10.0, "count"] == 3
    assert table.loc[10.0, "ti_representative"] == pytest.approx((1.0 + 1.28 * 0.2) / 10.0)


# timeseries ----------------------------------------------------------------------


def test_resample_monthly(index):
    v = synthetic.weibull_series(index, 8, 2, seed=1)
    monthly = vm.resample(v, "count")
    assert monthly.tolist() == [31 * 144, 28 * 144, 31 * 144]
    with pytest.raises(ValueError):
        vm.resample(v, "foo")


def test_resample_direction(index):
    d = pd.Series(np.where(np.arange(len(index)) % 2, 350.0, 10.0), index=index)
    mean_dir = vm.resample(d, "mean_dir", "1D")
    assert np.allclose(vm.direction_difference(mean_dir, 0.0), 0.0, atol=1e-9)
    assert np.allclose(vm.resample(d, "std_dir", "1D"), vm.std_direction([350.0, 10.0]))


def test_availability_and_gaps(index):
    v = synthetic.weibull_series(index, 8, 2, seed=1)
    v[(v.index.month == 2) & (v.index.day <= 14)] = np.nan
    avail = vm.availability(v)
    assert avail.iloc[0] == pytest.approx(1.0) and avail.iloc[1] == pytest.approx(0.5)
    gaps = vm.find_gaps(v.dropna())
    assert len(gaps) == 1 and gaps.loc[0, "n_missing"] == 14 * 144


def test_profiles(index):
    v = pd.Series(index.hour.astype(float), index=index)
    assert vm.diurnal_profile(v).tolist() == list(range(24))
    assert vm.month_hour_table(v).shape == (3, 24)


def test_align_and_combine():
    i = pd.date_range("2025", periods=4, freq="h")
    a, b = timeseries.align(pd.Series(1.0, i), pd.Series(2.0, i[1:]))
    assert len(a) == len(b) == 3
    wd = pd.Series([0.0, 90.0, 180.0, 270.0], i)
    out = timeseries.combine_by_direction(pd.Series(1.0, i), pd.Series(2.0, i), wd, 180.0)
    assert out.tolist() == [1.0, 1.0, 2.0, 1.0]


# ppm -----------------------------------------------------------------------------


def test_rews_weights_sum_to_one_and_symmetric():
    w = ppm.rews_weights([150.0, 100.0, 50.0], hub_height=100.0, diameter=120.0)
    assert w.sum() == pytest.approx(1.0)
    assert w[0] == pytest.approx(w[2])
    w_unsorted = ppm.rews_weights([50.0, 150.0, 100.0], 100.0, 120.0)
    assert w_unsorted.tolist() == pytest.approx([w[2], w[0], w[1]])


def test_rews_uniform_profile_and_veer():
    w = ppm.rews_weights([150.0, 100.0, 50.0], 100.0, 120.0)
    df = pd.DataFrame(np.full((2, 3), 8.0))
    assert ppm.rotor_equivalent_wind_speed(df, w).tolist() == pytest.approx([8.0, 8.0])
    veer = pd.DataFrame(np.full((2, 3), 20.0))
    assert ppm.rotor_equivalent_wind_speed(df, w, veer).iloc[0] < 8.0


def test_sector_correction_with_wrap():
    v = pd.Series([10.0, 10.0, 10.0])
    d = pd.Series([350.0, 10.0, 180.0])
    out = ppm.apply_sector_correction(v, d, [(340.0, 20.0, 1.1, 0.0)])
    assert out.tolist() == pytest.approx([11.0, 11.0, 10.0])
    with pytest.raises(ValueError):
        ppm.apply_sector_correction(v, d, [(0, 10, 1.0)])


def test_binned_power_curve():
    pc = ppm.binned_power_curve([4.9, 5.1, 5.2, 7.0], [100.0, 120.0, 110.0, 400.0])
    assert pc.loc[5.0, "count"] == 3 and pc.loc[5.0, "power_mean"] == pytest.approx(110.0)


def test_density_normalisation_and_cp():
    assert ppm.normalise_to_density(10.0, 1.225 * 8, 1.225) == pytest.approx(20.0)
    assert ppm.power_coefficient(0.5 * 1.225 * np.pi * 10.0**3, 10.0, 1.225, 2.0) == pytest.approx(1.0)


# binning ---------------------------------------------------------------------------


def test_bin_index():
    assert binning.bin_index([-1.0, 0.0, 0.99, 1.0, 2.0, np.nan], [0, 1, 2]).tolist() == [-1, 0, 0, 1, -1, -1]
    assert binning.centred_edges(0.0, 2.0, 1.0).tolist() == [-0.5, 0.5, 1.5, 2.5]
