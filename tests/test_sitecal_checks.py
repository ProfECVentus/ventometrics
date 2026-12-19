"""Site calibration quality checks (IEC 61400-12-3:2022 10.1 and 11.1), synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from ventometrics import sitecal

NOISE = 0.08  # m/s


def campaign(n=6000, drift=0.0, seed=3):
    """Time ordered records: ratio depends on direction and shear, plus noise. ``drift`` adds a
    change of the ratio over time (a non-converging bin)."""
    rng = np.random.default_rng(seed)
    v = rng.uniform(4, 16, n)
    wd = rng.uniform(80, 140, n)
    alpha = rng.normal(0.15, 0.06, n)
    ratio = 1.0 + 0.003 * (wd - 80) / 10 + 0.1 * (alpha - 0.15) + drift * np.linspace(0, 1, n)
    return pd.DataFrame({"v_ref": v, "wd": wd, "alpha": alpha, "v_tur": v * ratio + rng.normal(0, NOISE, n)})


@pytest.fixture(scope="module")
def sc():
    return campaign()


def test_kfold_folds_are_contiguous_and_equal(sc):
    r = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"])
    assert len(r.folds) == 10
    assert r.folds["start"].iloc[0] == 0 and r.folds["stop"].iloc[-1] == len(sc)
    assert (r.folds["start"].iloc[1:].to_numpy() == r.folds["stop"].iloc[:-1].to_numpy()).all()
    assert r.folds["n"].max() - r.folds["n"].min() <= 1
    assert r.by_direction is None


def test_kfold_parameters_per_method(sc):
    ratio = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"])
    assert (ratio.folds["n_params"] == 6).all()  # six 10 degree bins from 80 to 140
    reg = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"], method="regression")
    assert (reg.folds["n_params"] == 12).all()
    shear = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])
    assert (shear.folds["n_params"] > 6).all()
    assert (shear.folds["f"] == shear.folds["n"] - shear.folds["n_params"]).all()


def test_kfold_equations(sc):
    r = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])
    row = r.folds.iloc[3]
    assert row["s"] == pytest.approx(row["d_std"] * np.sqrt((row["n"] - 1) / (row["f"] * row["n"])))
    assert r.s_sc == pytest.approx(np.sqrt((r.folds["s"] ** 2).sum() / 10))
    # the residual scatter is the noise plus what the shear bins cannot resolve
    assert NOISE <= r.folds["d_std"].mean() < 1.5 * NOISE
    assert r.folds["sccp_mean"].mean() == pytest.approx(1.0, abs=0.002)


def test_kfold_shear_bins_reduce_the_scatter(sc):
    direction_only = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"])
    with_shear = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"], sc["alpha"])
    assert with_shear.folds["d_std"].mean() < direction_only.folds["d_std"].mean()


def test_kfold_per_direction(sc):
    r = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"], per_direction=True)
    s_bin = r.by_direction.attrs["s_sc"]
    assert list(s_bin.index) == [80.0, 90.0, 100.0, 110.0, 120.0, 130.0]
    assert (s_bin > r.s_sc).all()  # fewer records per bin, larger uncertainty


def test_kfold_input_checks(sc):
    with pytest.raises(ValueError, match="at least 2"):
        sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"], k=1)
    with pytest.raises(ValueError, match="method"):
        sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"], method="cfd")
    with pytest.raises(ValueError, match="too few"):
        sitecal.kfold_uncertainty([5.0] * 3, [5.0] * 3, [90.0] * 3)


def test_kfold_uncovered_cells_are_left_out():
    sc = campaign(n=600)
    sc.loc[540:, "wd"] = 200.0  # a direction only the last fold has
    r = sitecal.kfold_uncertainty(sc["v_ref"], sc["v_tur"], sc["wd"])
    assert r.folds["n"].iloc[-1] == 0
    assert np.isnan(r.folds["s"].iloc[-1])
    assert np.isnan(r.s_sc)


def test_cumulative_self_consistency(sc):
    factors, _, _ = sitecal.correction_matrix(sc["v_ref"], sc["v_tur"], sc["wd"])
    cum = sitecal.cumulative_self_consistency(factors, sc["v_ref"], sc["v_tur"], sc["wd"])
    first = cum[cum["dbin"] == 80.0]
    assert first["n"].iloc[0] == 1 and first["hours"].iloc[5] == pytest.approx(1.0)
    assert first["cum_mean"].iloc[-1] == pytest.approx(1.0, abs=0.002)


def test_convergence_stationary_data_converges(sc):
    factors, _, _ = sitecal.correction_matrix(sc["v_ref"], sc["v_tur"], sc["wd"])
    check = sitecal.convergence_check(factors, sc["v_ref"], sc["v_tur"], sc["wd"])
    assert check["converged"].all()
    assert (check["n_from"] == np.maximum(96, np.ceil(0.25 * check["n"]))).all()
    assert (check["max_deviation"] <= 0.005).all()


def test_convergence_drift_fails():
    sc = campaign(drift=0.04)
    factors, _, _ = sitecal.correction_matrix(sc["v_ref"], sc["v_tur"], sc["wd"])
    check = sitecal.convergence_check(factors, sc["v_ref"], sc["v_tur"], sc["wd"])
    assert not check["converged"].any()


def test_convergence_short_bin_fails():
    sc = campaign(n=300)
    factors, _, _ = sitecal.correction_matrix(sc["v_ref"], sc["v_tur"], sc["wd"])
    check = sitecal.convergence_check(factors, sc["v_ref"], sc["v_tur"], sc["wd"])
    assert (check["n"] < 96).all()
    assert not check["converged"].any()
    assert check["max_deviation"].isna().all()


def test_shear_pair_mounting_guard():
    a = sitecal.shear_exponent_pair(8.0, 7.0, 78.0, 40.0)
    assert sitecal.shear_exponent_pair(8.0, 7.0, 78.0, 40.0, mounting=("side", "Side")) == a
    with pytest.raises(ValueError, match="top mounted"):
        sitecal.shear_exponent_pair(8.0, 7.0, 80.0, 40.0, mounting=("top", "side"))
    with pytest.raises(ValueError, match="mounting must be"):
        sitecal.shear_exponent_pair(8.0, 7.0, 80.0, 40.0, mounting=("boom",))
