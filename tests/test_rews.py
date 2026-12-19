"""REWS after IEC 61400-12-1, 9.1.3.2 and Annex Q (synthetic values and the norm example)."""

import numpy as np
import pandas as pd
import pytest

from ventometrics import ppm

# Table 3 of IEC 61400-12-1:2022 (same example in 2017): H = 80 m, D = 100 m
HEIGHTS = [116.0, 100.0, 80.0, 60.0, 40.0]
SPEEDS = [11.46, 10.43, 9.24, 7.81, 6.05]
TABLE3_WEIGHTS = [16.31, 21.04, 25.3, 23.16, 14.24]  # %, as printed (sum 100.05)


def test_rews_weights_table3():
    w = ppm.rews_weights(HEIGHTS, 80.0, 100.0)
    assert w.sum() == pytest.approx(1.0)
    # exact integration; the printed table is rounded and sums to 100.05 %
    np.testing.assert_allclose(100 * w, TABLE3_WEIGHTS, atol=0.05)


def test_rews_table3_value():
    w = ppm.rews_weights(HEIGHTS, 80.0, 100.0)
    v = ppm.rotor_equivalent_wind_speed(np.array([SPEEDS]), w)
    assert v[0] == pytest.approx(9.38, abs=0.005)
    df = pd.DataFrame([SPEEDS, SPEEDS])
    assert ppm.rotor_equivalent_wind_speed(df, w).tolist() == pytest.approx([v[0], v[0]])


def test_rews_weights_by_segment_integration():
    # segment 108 m to 130 m of the example: g(z) of Equation (8) by numerical integration of c(z)
    z = np.linspace(108.0, 130.0, 200001)
    c = 2 * np.sqrt(np.clip(50.0**2 - (z - 80.0) ** 2, 0, None))
    area = np.sum((c[1:] + c[:-1]) / 2 * np.diff(z))
    w = ppm.rews_weights(HEIGHTS, 80.0, 100.0)
    assert w[0] == pytest.approx(area / (np.pi * 50.0**2), rel=1e-5)


def test_rews_veer_q1():
    w = ppm.rews_weights(HEIGHTS, 80.0, 100.0)
    v = np.array([SPEEDS])
    phi = np.array([[10.0, 5.0, 0.0, -5.0, -10.0]])
    expected = (np.sum(w * (np.array(SPEEDS) * np.cos(np.radians(phi[0]))) ** 3)) ** (1 / 3)
    assert ppm.rotor_equivalent_wind_speed(v, w, phi)[0] == pytest.approx(expected)
    assert ppm.rotor_equivalent_wind_speed(v, w, np.zeros_like(phi))[0] == pytest.approx(
        ppm.rotor_equivalent_wind_speed(v, w)[0]
    )


def test_rews_missing_height_gives_nan():
    w = ppm.rews_weights(HEIGHTS, 80.0, 100.0)
    df = pd.DataFrame([SPEEDS, [np.nan] + SPEEDS[1:]])
    out = ppm.rotor_equivalent_wind_speed(df, w)
    assert np.isfinite(out.iloc[0]) and np.isnan(out.iloc[1])


def test_height_outside_rotor_has_zero_weight():
    w = ppm.rews_weights([150.0, 100.0, 50.0, 10.0], 100.0, 120.0)
    assert w[3] == 0.0 and w.sum() == pytest.approx(1.0)


def test_check_rews_heights():
    ok = ppm.check_rews_heights([125.0, 80.0, 35.0], 80.0, 100.0)
    assert ok == {
        "n_in_rotor": 3,
        "at_least_three": True,
        "above_hub": True,
        "hub": True,
        "lower": True,
        "upper": True,
        "ok": True,
    }
    # Table 3 heights: 116 m in [113.3, 130], 40 m in [30, 46.7]
    assert ppm.check_rews_heights(HEIGHTS, 80.0, 100.0)["ok"]
    low_top = ppm.check_rews_heights([110.0, 80.0, 40.0], 80.0, 100.0)
    assert low_top["above_hub"] and not low_top["upper"] and not low_top["ok"]
    no_top = ppm.check_rews_heights([80.0, 60.0, 35.0], 80.0, 100.0)
    assert not no_top["above_hub"] and not no_top["upper"] and not no_top["ok"]
    two = ppm.check_rews_heights([125.0, 80.8, 35.0, 200.0], 80.0, 100.0)
    assert two["n_in_rotor"] == 3 and two["hub"]  # 80.8 m within 1 %
    off_hub = ppm.check_rews_heights([125.0, 82.0, 35.0], 80.0, 100.0)
    assert not off_hub["hub"] and not off_hub["ok"]
    few = ppm.check_rews_heights([125.0, 35.0], 80.0, 100.0)
    assert not few["at_least_three"]
