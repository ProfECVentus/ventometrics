"""Tests for ventometrics.powermeas (synthetic values only)."""

import numpy as np
import pandas as pd
import pytest

from ventometrics import powermeas as pm


def test_check_equipment():
    out = pm.check_equipment("0.2S", "0,5", vt_class=0.2)
    assert list(out["device"]) == ["current transformers", "voltage transformers", "power transducer"]
    assert out["ok"].all()
    assert (out["requirement"] == "shall").all()
    bad = pm.check_equipment(1, 0.5, transducer=False)
    assert list(bad["ok"]) == [False, True]
    assert bad["requirement"].iloc[-1] == "should"
    with pytest.raises(ValueError, match="accuracy class"):
        pm.check_equipment("A", 0.5)


def test_check_range():
    r = pm.check_range(-500, 2500, 2000)
    assert r["guide_min"] == -500 and r["guide_max"] == 2500
    assert r["share_max"] == 1.25 and r["covers_guide"]
    assert not pm.check_range(0, 2500, 2000)["covers_guide"]
    assert not pm.check_range(-500, 2200, 2000)["covers_guide"]
    with pytest.raises(ValueError):
        pm.check_range(10, 0, 2000)
    with pytest.raises(ValueError):
        pm.check_range(-500, 2500, 0)


def test_range_exceedance():
    rng = np.random.default_rng(3)
    p_max = pd.Series(rng.uniform(100, 2300, 500))
    p_min = p_max - rng.uniform(50, 400, 500)
    ok = pm.range_exceedance(p_max, p_min, -500, 2500)
    assert ok.ok and ok.n == 500 and ok.n_exceeded == 0
    assert ok.headroom_max == pytest.approx(2500 - p_max.max())
    assert ok.headroom_min == pytest.approx(p_min.min() + 500)

    p_max[[3, 7]] = 2500.0  # clipped at the limit
    p_min[11] = -520.0
    p_max[20] = np.nan
    bad = pm.range_exceedance(p_max, p_min, -500, 2500)
    assert not bad.ok and bad.n == 499
    assert list(bad.flags[bad.flags].index) == [3, 7, 11]
    assert not bad.flags[20]
    # tolerance: 0.2 % of 3000 kW = 6 kW before the limit
    p_max[30] = 2495.0
    assert pm.range_exceedance(p_max, p_min, -500, 2500, tolerance=0.002).flags[30]
    assert not pm.range_exceedance(p_max, p_min, -500, 2500).flags[30]
    with pytest.raises(ValueError):
        pm.range_exceedance(p_max, p_min, 0, 0)
    empty = pm.range_exceedance([np.nan], [np.nan], -500, 2500)
    assert empty.n == 0 and not empty.ok and np.isnan(empty.observed_max)


def test_ct_limit():
    assert pm.ct_limit("0.5", [0.05, 0.2, 1.0, 1.5]).tolist() == [1.5, 0.75, 0.5, 0.5]
    assert pm.ct_limit(0.5, 0.01) == 1.5  # below the table: first value
    assert pm.ct_limit("0,2s", 0.01) == 0.75
    assert pm.ct_limit("0.2S", 0.2) == 0.2
    assert pm.ct_limit(1.0, 0.2) == 1.5
    assert pm.ct_limit("0.5", 0.6) == pytest.approx(0.75 + (0.5 - 0.75) * 0.5)
    with pytest.raises(ValueError, match="unknown class"):
        pm.ct_limit("3", 0.2)


def test_power_uncertainties_e14_to_e16():
    p = np.array([0.0, 1000.0, -100.0])
    np.testing.assert_allclose(pm.u_current_transformers(p), 0.0043301 * np.abs(p), rtol=1e-4)  # 0,43 %
    np.testing.assert_allclose(pm.u_voltage_transformers(p), 0.0028868 * np.abs(p), rtol=1e-4)  # 0,29 %
    lim = pm.ct_limit("0.2S", p / 2000)
    np.testing.assert_allclose(pm.u_current_transformers(p, lim), lim / 100 * np.abs(p) / np.sqrt(3))
    assert pm.u_power_transducer(2500.0) == pytest.approx(7.217, abs=1e-3)
    assert pm.u_daq_power(3000.0, 0.002) == pytest.approx(6.0)
