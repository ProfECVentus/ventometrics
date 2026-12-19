"""Turbulence normalisation after IEC 61400-12-1 Annex M, with synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from ventometrics import tinorm

AREA = 8000.0  # about 101 m rotor
TRUE = dict(p_rated=2000.0, v_cut_in=3.0, cp_max=0.45)


@pytest.fixture(scope="module")
def truth():
    return tinorm.initial_zero_ti_curve(area=AREA, **TRUE)


@pytest.fixture(scope="module")
def records(truth):
    """10 minute records of a turbine that follows ``truth`` at every instant (the Annex M model)."""
    rng = np.random.default_rng(1)
    n = 6000
    v = rng.uniform(2.0, 20.0, n)
    ti = rng.uniform(0.04, 0.22, n)
    p = tinorm.simulate_10min_power(truth, v, ti) + rng.normal(0.0, 5.0, n)
    return v, p, ti


def test_zero_turbulence_returns_the_curve(truth):
    v = np.array([2.0, 5.0, 9.3, 30.0])
    assert np.allclose(tinorm.simulate_10min_power(truth, v, 0.0), np.interp(v, *truth))


def test_linear_curve_is_not_changed_by_averaging():
    curve = (np.array([0.0, 100.0]), np.array([0.0, 1000.0]))
    assert tinorm.simulate_10min_power(curve, 10.0, 0.2) == pytest.approx(100.0, rel=1e-6)


def test_ankle_gains_and_knee_loses(truth):
    sim = tinorm.simulate_10min_power
    assert sim(truth, 6.0, 0.15) > sim(truth, 6.0, 0.0)
    v_rated = (2 * 2000e3 / (1.225 * 0.45 * AREA)) ** (1 / 3)
    assert sim(truth, v_rated, 0.15) < sim(truth, v_rated, 0.0)


def test_series_keeps_index(truth):
    v = pd.Series([5.0, 8.0], index=["a", "b"])
    out = tinorm.simulate_10min_power(truth, v, 0.1)
    assert list(out.index) == ["a", "b"]


def test_initial_curve_shape(truth):
    v, p = truth
    v_rated = (2 * 2000e3 / (1.225 * 0.45 * AREA)) ** (1 / 3)
    assert v[-1] == tinorm.V_FAR
    assert p[v < 3.0].max() == 0.0
    assert p[v >= v_rated].min() == pytest.approx(2000.0)
    assert np.diff(v).max() <= tinorm.V_FAR  # grid includes the far end
    assert np.diff(v[v <= v_rated]).max() <= 0.1 + 1e-12
    with pytest.raises(ValueError, match="0.1 m/s"):
        tinorm.initial_zero_ti_curve(area=AREA, step=0.2, **TRUE)


def test_zero_ti_curve_recovers_parameters(records):
    curve = tinorm.zero_ti_power_curve(*records, area=AREA)
    assert curve.converged
    assert curve.iterations <= 5
    assert curve.p_rated == pytest.approx(2000.0, rel=0.01)
    assert curve.cp_max == pytest.approx(0.45, abs=0.01)
    assert abs(curve.v_cut_in - 3.0) <= 0.5


def test_normalised_power_matches_the_model(records, truth):
    v, p, ti = records
    curve = tinorm.zero_ti_power_curve(v, p, ti, area=AREA)
    p10 = tinorm.normalise_turbulence(v, p, ti, 0.10, curve=curve)
    expected = tinorm.simulate_10min_power(truth, v, 0.10)
    # the noise of 5 kW per record stays, the bias is gone
    assert np.mean(p10 - expected) == pytest.approx(0.0, abs=2.0)
    assert np.sqrt(np.mean((p10 - expected) ** 2)) < 15.0


def test_normalising_to_the_measured_ti_changes_nothing(records):
    v, p, ti = records
    curve = tinorm.zero_ti_power_curve(v, p, ti, area=AREA)
    assert np.allclose(tinorm.normalise_turbulence(v, p, ti, ti, curve=curve), p)


def test_reference_ti_as_function_and_series(records):
    v, p, ti = records
    ps = pd.Series(p)
    out = tinorm.normalise_turbulence(v, ps, ti, lambda s: np.where(s < 10, 0.12, 0.08), area=AREA)
    assert isinstance(out, pd.Series)
    assert out.index.equals(ps.index)


def test_needs_curve_or_area(records):
    with pytest.raises(ValueError, match="curve or area"):
        tinorm.normalise_turbulence(*records)


def test_needs_three_bins():
    with pytest.raises(ValueError, match="three complete bins"):
        tinorm.zero_ti_power_curve([5.0] * 3, [100.0] * 3, [0.1] * 3, area=AREA)


def test_uncertainty_rules():
    assert tinorm.u_tinorm([100.0], [100.0 + np.sqrt(3)])[0] == pytest.approx(1.0)
    assert tinorm.u_ti_without_normalisation([100.0], [100.0 + np.sqrt(3)])[0] == pytest.approx(2.0)


def test_uncertainty_table(records):
    v, p, ti = records
    with_norm = tinorm.tinorm_uncertainty(v, p, ti, area=AREA)
    without = tinorm.tinorm_uncertainty(v, p, ti, area=AREA, normalised=False)
    for table in (with_norm, without):
        assert {"bin_centre", "n", "v", "p_a", "p_b", "u_tinorm"} <= set(table.columns)
        assert (table["u_tinorm"] >= 0).all()
    # above rated with no turbulence effect left both are small, around the knee they are not
    knee = with_norm.loc[(with_norm["bin_centre"] >= 9) & (with_norm["bin_centre"] <= 11), "u_tinorm"]
    assert knee.max() > 5.0
