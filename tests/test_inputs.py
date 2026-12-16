"""Input types and edge cases: lists, arrays, Series and DataFrames give the same numbers, bad input fails clearly."""

import numpy as np
import pandas as pd
import pytest

import ventometrics as vm

V = np.random.default_rng(0).weibull(2.0, 3000) * 8.0
D = np.random.default_rng(1).uniform(180, 270, 3000)


@pytest.mark.parametrize("convert", [list, np.asarray, pd.Series], ids=["list", "array", "series"])
@pytest.mark.parametrize(
    "func",
    [
        vm.std_direction,
        vm.mean_direction,
        vm.power_density,
        lambda x: vm.weibull_fit(x).A,
    ],
    ids=["std_direction", "mean_direction", "power_density", "weibull"],
)
def test_same_result_for_all_1d_types(func, convert):
    data = D if func in (vm.std_direction, vm.mean_direction) else V
    assert float(func(convert(data))) == pytest.approx(float(func(data)), rel=1e-12)


def test_dataframe_gives_one_result_per_column():
    df = pd.DataFrame({"a": D, "b": D + 10})
    assert list(vm.std_direction(df).index) == ["a", "b"]
    assert vm.mean_direction(df)["b"] == pytest.approx(vm.mean_direction(D + 10))
    arr_result = vm.std_direction(df.to_numpy())
    assert arr_result == pytest.approx(vm.std_direction(df).to_numpy())


def test_nan_is_ignored_everywhere():
    v = np.append(V, [np.nan] * 50)
    d = np.append(D, [np.nan] * 50)
    assert vm.weibull_fit(v).A == pytest.approx(vm.weibull_fit(V).A)
    assert vm.std_direction(d) == pytest.approx(vm.std_direction(D))
    assert vm.mean_direction(d) == pytest.approx(vm.mean_direction(D))
    assert vm.speed_histogram(v).sum() == pytest.approx(1.0)


def test_calms_do_not_break_ls_and_mle():
    v = np.append(V, np.zeros(100))
    for method in ("ls", "mle"):
        assert np.isfinite(vm.weibull_fit(v, method).k)


@pytest.mark.parametrize("data", [[], [np.nan, np.nan]], ids=["empty", "all_nan"])
def test_no_valid_data_gives_nan_not_a_crash(data):
    assert np.isnan(vm.std_direction(data))
    assert np.isnan(vm.mean_direction(data))
    assert np.isnan(vm.weibull_fit(data).A)
    assert np.isnan(vm.power_density(data))


def test_histogram_without_valid_data_raises():
    with pytest.raises(ValueError):
        vm.speed_histogram([np.nan, np.nan])


def test_time_functions_need_datetime_index():
    with pytest.raises(TypeError):
        vm.resample(pd.Series([1.0, 2.0]))
    with pytest.raises(TypeError):
        vm.diurnal_profile(pd.Series([1.0, 2.0]))


def test_inputs_are_not_modified():
    s = pd.Series([10.0, 10.0])
    d = pd.Series([0.0, 180.0])
    s_copy = s.copy()
    from ventometrics import ppm

    ppm.apply_sector_correction(s, d, [(350.0, 10.0, 2.0, 0.0)])
    pd.testing.assert_series_equal(s, s_copy)
