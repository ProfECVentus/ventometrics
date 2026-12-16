"""Known answer tests: results are checked against independent calculations or published values."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats
from scipy.special import gamma

import ventometrics as vm
from ventometrics import ppm, synthetic


def test_yamartino_against_hand_calculation():
    d = np.array([10.0, 20.0, 30.0])
    s = np.mean(np.sin(np.radians(d)))
    c = np.mean(np.cos(np.radians(d)))
    eps = np.sqrt(1 - s**2 - c**2)
    expected = np.degrees(np.arcsin(eps) * (1 + (2 / np.sqrt(3) - 1) * eps**3))
    assert vm.std_direction(d) == pytest.approx(expected, rel=1e-12)
    assert vm.std_direction(d) == pytest.approx(np.std(d), rel=0.01)  # small spread: close to linear std


def test_yamartino_close_to_circular_std_for_small_spread():
    d = synthetic.direction_series(pd.RangeIndex(20_000), 200.0, 8.0, seed=11)
    assert vm.std_direction(d) == pytest.approx(np.degrees(stats.circstd(np.radians(d))), rel=0.02)


def test_weibull_mle_equals_scipy():
    v = np.random.default_rng(3).weibull(1.8, 5000) * 7.0
    k, _, a = stats.weibull_min.fit(v, floc=0)
    fit = vm.weibull_fit(v, "mle")
    # own Newton iteration against scipy's general optimiser (looser stopping rule)
    assert (fit.A, fit.k) == pytest.approx((a, k), rel=1e-4)


def test_weibull_wasp_meets_its_two_conditions():
    """WAsP: the fit reproduces the mean of v³ and the probability of exceeding the mean speed."""
    v = np.random.default_rng(4).weibull(2.4, 30_000) * 9.0
    fit = vm.weibull_fit(v, "wasp")
    assert fit.A**3 * gamma(1 + 3 / fit.k) == pytest.approx(np.mean(v**3), rel=1e-9)
    assert np.exp(-((v.mean() / fit.A) ** fit.k)) == pytest.approx(np.mean(v > v.mean()), abs=1e-9)


def test_weibull_ls_exact_on_ideal_quantiles():
    n = 2000
    f = (np.arange(1, n + 1) - 0.5) / n
    v = 8.0 * (-np.log(1 - f)) ** (1 / 2.0)  # exact Weibull quantiles at the plotting positions
    fit = vm.weibull_fit(v, "ls")
    assert (fit.A, fit.k) == pytest.approx((8.0, 2.0), rel=1e-9)


def test_weibull_pdf_integrates_to_one_and_matches_cdf():
    fit = vm.WeibullFit(8.0, 2.0)
    total, _ = integrate.quad(fit.pdf, 0, np.inf)
    part, _ = integrate.quad(fit.pdf, 0, 10.0)
    assert total == pytest.approx(1.0, abs=1e-8)
    assert part == pytest.approx(fit.cdf(10.0), abs=1e-8)
    assert fit.pdf(5.0) == pytest.approx(stats.weibull_min.pdf(5.0, 2.0, scale=8.0))


def test_air_density_dry_and_humid_reference():
    assert vm.air_density(15.0, 1013.25) == pytest.approx(101325 / (287.05 * 288.15), rel=1e-12)
    # 20 °C, 1000 hPa, 50 % RH: moist air about 1.183 kg/m³ (dry 1.189)
    assert vm.air_density(20.0, 1000.0, 50.0) == pytest.approx(1.1833, abs=5e-4)


def test_pressure_at_height_against_standard_atmosphere():
    # ISA: 1013.25 hPa at 0 m, about 1001.3 hPa at 100 m
    assert vm.pressure_at_height(1013.25, 15.0, 0.0, 100.0) == pytest.approx(1001.3, abs=0.1)
    p_up = vm.pressure_at_height(1000.0, 10.0, 0.0, 50.0)
    assert vm.pressure_at_height(p_up, 10.0, 50.0, 0.0) == pytest.approx(1000.0, rel=1e-12)


def test_rews_weights_against_numerical_integration():
    hub, d, heights = 110.0, 130.0, [170.0, 140.0, 110.0, 80.0, 50.0]
    r = d / 2
    bounds = [hub + r, 155.0, 125.0, 95.0, 65.0, hub - r]

    def chord(z):
        return 2 * np.sqrt(max(r**2 - (z - hub) ** 2, 0.0))

    expected = [
        integrate.quad(chord, lo, hi)[0] / (np.pi * r**2) for hi, lo in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    assert ppm.rews_weights(heights, hub, d) == pytest.approx(expected, rel=1e-8)


def test_shear_timeseries_equals_polyfit_per_row():
    rng = np.random.default_rng(8)
    heights = np.array([40.0, 60.0, 80.0, 100.0])
    arr = rng.uniform(3, 15, size=(50, 4))
    expected = [np.polyfit(np.log(heights), np.log(row), 1)[0] for row in arr]
    assert vm.shear_exponent(arr, heights, "timeseries") == pytest.approx(expected, rel=1e-10)


def test_resample_mean_dir_equals_groupwise_mean_direction():
    idx = pd.date_range("2025-01-01", periods=6 * 24 * 5, freq="10min")
    d = synthetic.direction_series(idx, 350.0, 30.0, seed=2)
    daily = vm.resample(d, "mean_dir", "1D", label="left", closed="left")
    expected = d.groupby(d.index.floor("D")).apply(vm.mean_direction)
    assert np.allclose(vm.direction_difference(daily.to_numpy(), expected.to_numpy()), 0.0, atol=1e-9)
    std_daily = vm.resample(d, "std_dir", "1D", label="left", closed="left")
    assert std_daily.to_numpy() == pytest.approx(d.groupby(d.index.floor("D")).apply(vm.std_direction).to_numpy())


def test_binned_power_curve_against_manual_groupby():
    rng = np.random.default_rng(1)
    v = rng.uniform(3, 15, 5000)
    p = np.clip((v - 3) ** 3, 0, 1500) + rng.normal(0, 20, v.size)
    pc = ppm.binned_power_curve(v, p)
    bins = np.round(v / 0.5) * 0.5
    sel = bins == 8.0
    assert pc.loc[8.0, "power_mean"] == pytest.approx(p[sel].mean())
    assert pc.loc[8.0, "ws_mean"] == pytest.approx(v[sel].mean())
    assert pc.loc[8.0, "count"] == sel.sum()


def test_power_coefficient_and_density_normalisation_reference():
    # 1 MW at 10 m/s, D = 80 m, rho = 1.225: Cp = 1e6 / (0.5 * 1.225 * pi * 40² * 1000) = 0.32481
    assert ppm.power_coefficient(1e6, 10.0, 1.225, 80.0) == pytest.approx(0.32481, abs=1e-5)
    assert ppm.normalise_to_density(10.0, 1.1, 1.225) == pytest.approx(10.0 * (1.1 / 1.225) ** (1 / 3))


def test_rews_weights_single_height_rounding_edge():
    """Regression: rounding at the rotor tips made sqrt negative (found by hypothesis on numpy 1.24)."""
    w = ppm.rews_weights([50.0], hub_height=50.0, diameter=40.00000764429624)
    assert w.tolist() == pytest.approx([1.0])


@pytest.mark.parametrize(("a", "k"), [(7.0, 2.0), (9.5, 1.6), (5.0, 3.2), (11.0, 1.1), (6.0, 0.8), (8.0, 6.0)])
def test_weibull_mle_without_scipy_matches_scipy(a, k):
    v = a * np.random.default_rng(7).weibull(k, 20_000)
    fit = vm.weibull_fit(v, method="mle")
    k_ref, _, a_ref = stats.weibull_min.fit(v, floc=0)
    # scipy's general optimiser stops at a looser tolerance than the Newton iteration
    assert fit.k == pytest.approx(k_ref, rel=1e-4)
    assert fit.A == pytest.approx(a_ref, rel=1e-4)


def test_weibull_mle_solves_likelihood_equation():
    v = 8.0 * np.random.default_rng(3).weibull(2.3, 5_000)
    fit = vm.weibull_fit(v, method="mle")
    lv = np.log(v)
    vk = v**fit.k
    residual = 1.0 / fit.k + lv.mean() - (vk * lv).sum() / vk.sum()
    assert abs(residual) < 1e-10
    assert fit.A == pytest.approx(np.mean(vk) ** (1.0 / fit.k), rel=1e-12)


def test_weibull_mle_large_speeds_do_not_overflow():
    v = 1e6 * np.random.default_rng(5).weibull(4.0, 2_000)
    fit = vm.weibull_fit(v, method="mle")
    assert np.isfinite(fit.A) and np.isfinite(fit.k)
    assert fit.k == pytest.approx(4.0, rel=0.05)


def test_weibull_gamma_matches_scipy():
    fit = vm.WeibullFit(A=8.3, k=2.1)
    assert fit.mean == pytest.approx(8.3 * gamma(1 + 1 / 2.1), rel=1e-14)
    assert fit.power_density(1.2) == pytest.approx(0.5 * 1.2 * 8.3**3 * gamma(1 + 3 / 2.1), rel=1e-14)


def test_package_does_not_import_scipy():
    code = "import sys, ventometrics; assert not any(m.split('.')[0] == 'scipy' for m in sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)
