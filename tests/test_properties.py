"""Property based tests (hypothesis): rules that must hold for any input, not only for chosen examples."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import ventometrics as vm
from ventometrics import binning, mcp, ppm

directions = arrays(np.float64, st.integers(2, 200), elements=st.floats(0, 360, exclude_max=True))
speeds = arrays(np.float64, st.integers(50, 300), elements=st.floats(0.5, 30))
angle = st.floats(-720, 720)


@given(directions, angle)
def test_mean_direction_rotates_with_the_data(d, theta):
    u, v = vm.wind_components(d)
    if np.hypot(u.mean(), v.mean()) < 1e-3:  # mean vector close to zero: direction undefined
        return
    rotated = vm.mean_direction(d + theta)
    assert abs(vm.direction_difference(rotated, vm.mean_direction(d) + theta)) < 1e-6


@given(directions, angle)
def test_std_direction_rotation_invariant_and_bounded(d, theta):
    s = vm.std_direction(d)
    assert 0.0 <= s <= 103.93
    assert vm.std_direction(d + theta) == pytest.approx(s, abs=1e-6)


@given(directions, directions)
def test_direction_difference_range(a, b):
    n = min(a.size, b.size)
    diff = vm.direction_difference(a[:n], b[:n])
    assert np.all((diff >= -180.0) & (diff < 180.0))


@given(directions, st.integers(1, 36))
def test_sector_index_in_range(d, n):
    idx = vm.sector_index(d, n)
    assert np.all((idx >= 0) & (idx < n))


@settings(deadline=None, max_examples=40)
@given(
    st.integers(0, 2**32 - 1),
    st.integers(200, 3000),
    st.floats(3, 15),
    st.floats(1.2, 4.0),
    st.floats(0.1, 10),
    st.sampled_from(["wasp", "ls", "mle"]),
)
def test_weibull_scale_equivariance(seed, n, a, k, c, method):
    """Scaling all speeds by c scales A by c and leaves k unchanged."""
    v = a * np.random.default_rng(seed).weibull(k, n)
    f1, f2 = vm.weibull_fit(v, method), vm.weibull_fit(v * c, method)
    assert f2.A == pytest.approx(c * f1.A, rel=1e-4)
    assert f2.k == pytest.approx(f1.k, rel=1e-4)


@given(speeds)
def test_weibull_never_crashes_or_warns(v):
    for method in ("wasp", "ls", "mle"):
        fit = vm.weibull_fit(v, method)
        assert (np.isnan(fit.A) and np.isnan(fit.k)) or (fit.A > 0 and fit.k > 0)


@given(speeds)
def test_histogram_normalised_and_counts(v):
    assert vm.speed_histogram(v).sum() == pytest.approx(1.0)
    assert vm.speed_histogram(v, normalize=False).sum() == v.size


@given(
    st.lists(st.floats(-0.99, 0.99), min_size=1, max_size=8, unique=True),
    st.floats(50, 200),
    st.floats(40, 250),
)
def test_rews_weights_positive_and_sum_to_one(rel_heights, hub, diameter):
    heights = hub + np.array(rel_heights) * diameter / 2
    if heights.size > 1 and np.min(np.diff(np.sort(heights))) < 1e-6:
        return
    w = ppm.rews_weights(heights, hub, diameter)
    assert np.all(w >= 0) and w.sum() == pytest.approx(1.0)


@given(arrays(np.float64, st.integers(1, 100), elements=st.floats(-5, 25)))
def test_bin_index_consistent_with_edges(x):
    edges = np.arange(0.0, 21.0)
    idx = binning.bin_index(x, edges)
    inside = idx >= 0
    assert np.all(edges[idx[inside]] <= x[inside])
    assert np.all(x[inside] < edges[idx[inside] + 1])
    assert np.all((x[~inside] < 0) | (x[~inside] >= 20))


@given(st.floats(-30, 40), st.floats(800, 1050), st.floats(0, 100))
def test_air_density_plausible_and_humidity_lowers_it(t, p, rh):
    rho = vm.air_density(t, p, rh)
    assert 0.85 < rho < 1.6
    assert rho <= vm.air_density(t, p, 0.0)


# extensions ------------------------------------------------------------------------------


@given(
    arrays(np.float64, st.integers(1, 50), elements=st.floats(0, 40)),
    st.floats(0.5, 1.5),
    st.floats(-1, 1),
    st.floats(0.5, 1.5),
    st.floats(-1, 1),
)
def test_recalibrate_round_trip(v, s1, o1, s2, o2):
    back = vm.recalibrate(vm.recalibrate(v, s1, o1, s2, o2), s2, o2, s1, o1)
    np.testing.assert_allclose(back, v, rtol=1e-9, atol=1e-9)


@given(directions, angle)
def test_offset_direction_round_trip(d, offset):
    back = vm.offset_direction(vm.offset_direction(d, offset), -offset)
    assert np.all(np.abs(vm.direction_difference(back, d)) < 1e-6)


@given(directions, st.floats(0, 360, exclude_max=True), st.floats(0, 360, exclude_max=True))
def test_in_sector_complement(d, lo, hi):
    if lo == hi:
        return
    inside = vm.in_sector(d, lo, hi)
    outside = vm.in_sector(d, hi, lo)
    assert np.all(inside ^ outside)


@given(speeds, st.integers(1, 36))
def test_frequency_table_sums_and_marginals(v, n):
    d = np.linspace(0, 359, v.size)
    table = vm.frequency_table(v, d, n_sectors=n)
    assert table.to_numpy().sum() == pytest.approx(1.0)
    counts = vm.frequency_table(v, d, n_sectors=n, normalize=None)
    assert counts.to_numpy().sum() == v.size


@given(
    st.integers(0, 2**32 - 1),
    st.floats(0.5, 2.0),
    st.floats(-2.0, 2.0),
    st.sampled_from(["ols", "orthogonal", "variance_ratio", "speed_sort"]),
)
def test_mcp_methods_recover_exact_lines(seed, slope, offset, method):
    x = np.random.default_rng(seed).uniform(2, 20, 200)
    rel = mcp.fit_linear(x, slope * x + offset, method)
    assert rel.slope == pytest.approx(slope, rel=1e-6)
    assert rel.offset == pytest.approx(offset, abs=1e-6)


@given(st.floats(-20, 35), st.floats(850, 1050), st.floats(0, 200), st.floats(0, 200), st.floats(-0.01, 0.0))
def test_density_at_height_matches_gas_law(t, p, h1, h2, lapse):
    rho = vm.density_at_height(vm.air_density(t, p), t, h1, h2, lapse)
    t2 = vm.temperature_at_height(t, h1, h2, lapse)
    p2 = vm.pressure_at_height(p, t, h1, h2, lapse_rate=lapse)
    assert rho == pytest.approx(vm.air_density(t2, p2), rel=1e-9)
