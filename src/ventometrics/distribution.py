"""Wind speed distributions: histograms, Weibull fits and power density."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._utils import as_float_array, drop_nan, per_column
from .direction import sector_centres, sector_index

__all__ = ["WeibullFit", "weibull_fit", "speed_histogram", "frequency_table", "weibull_by_sector", "power_density"]

_METHODS = ("wasp", "ls", "mle")


@dataclass(frozen=True)
class WeibullFit:
    """Two parameter Weibull distribution with scale ``A`` (m/s) and shape ``k``."""

    A: float
    k: float

    @property
    def mean(self) -> float:
        """Mean wind speed of the distribution."""
        return float(self.A * math.gamma(1.0 + 1.0 / self.k))

    def pdf(self, v):
        """Probability density at wind speed ``v``."""
        v = np.asarray(v, dtype=float)
        return (self.k / self.A) * (v / self.A) ** (self.k - 1.0) * np.exp(-((v / self.A) ** self.k))

    def cdf(self, v):
        """Probability of a wind speed below ``v``."""
        v = np.asarray(v, dtype=float)
        return 1.0 - np.exp(-((np.clip(v, 0.0, None) / self.A) ** self.k))

    def power_density(self, rho: float = 1.225) -> float:
        """Mean wind power density in W/m², ``0.5 * rho * A³ * Γ(1 + 3/k)``."""
        return float(0.5 * rho * self.A**3 * math.gamma(1.0 + 3.0 / self.k))


def _bisect(f: Callable[[float], float], lo: float, hi: float, xtol: float = 1e-12, max_iter: int = 200) -> float:
    """Root of ``f`` between ``lo`` and ``hi`` by bisection. ``f(lo)`` and ``f(hi)`` must differ in sign."""
    f_lo = f(lo)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if f_mid == 0.0 or hi - lo < xtol:
            return mid
        if np.sign(f_mid) == np.sign(f_lo):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _fit_wasp(v: np.ndarray) -> tuple[float, float]:
    """WAsP method: keeps the mean energy and the probability of exceeding the mean speed."""
    m3 = np.mean(v**3)
    v_mean = np.mean(v)
    p_exceed = np.mean(v > v_mean)

    def residual(k: float) -> float:
        with np.errstate(over="ignore", invalid="ignore"):
            a = (m3 / math.gamma(1.0 + 3.0 / k)) ** (1.0 / 3.0)
            return np.exp(-((v_mean / a) ** k)) - p_exceed

    # look for a sign change on a log grid of k, then solve exactly by bisection
    grid = np.logspace(-1.0, 2.0, 121)
    values = np.array([residual(k) for k in grid])
    change = np.flatnonzero(
        np.isfinite(values[:-1]) & np.isfinite(values[1:]) & (np.sign(values[:-1]) != np.sign(values[1:]))
    )
    if change.size == 0:  # degenerate data (for example nearly constant speeds): no WAsP solution
        return np.nan, np.nan
    i = change[0]
    k = _bisect(residual, grid[i], grid[i + 1])
    a = (m3 / math.gamma(1.0 + 3.0 / k)) ** (1.0 / 3.0)
    return float(a), float(k)


def _fit_ls(v: np.ndarray) -> tuple[float, float]:
    """Least squares fit of ln(-ln(1 - F)) against ln(v), median rank plotting positions."""
    v = np.sort(v[v > 0])
    f = (np.arange(1, v.size + 1) - 0.5) / v.size
    slope, intercept = np.polyfit(np.log(v), np.log(-np.log(1.0 - f)), 1)
    return float(np.exp(-intercept / slope)), float(slope)


def _fit_mle(v: np.ndarray, rtol: float = 1e-12, max_iter: int = 100) -> tuple[float, float]:
    """Maximum likelihood fit with location fixed at zero.

    The likelihood equations reduce to one equation for ``k``::

        1/k + mean(ln v) - sum(v^k ln v) / sum(v^k) = 0

    which is solved by Newton iteration. Then ``A = mean(v^k)^(1/k)``. The speeds are divided
    by their maximum first, so that ``v^k`` cannot overflow. ``k`` does not depend on this scale.
    """
    x = v[v > 0]
    scale = x.max()
    lx = np.log(x / scale)
    mean_lx = lx.mean()
    k = 1.2 / lx.std()  # start value from the moments of the Gumbel distribution of ln v
    for _ in range(max_iter):
        w = np.exp(k * lx)  # (v / scale)^k, between 0 and 1
        s0, s1, s2 = w.sum(), (w * lx).sum(), (w * lx**2).sum()
        f = 1.0 / k + mean_lx - s1 / s0
        df = -1.0 / k**2 - (s2 / s0 - (s1 / s0) ** 2)  # always negative, so f has one root
        k_new = k - f / df
        if k_new <= 0.0:  # keep k positive: step only half way to zero
            k_new = 0.5 * k
        if abs(k_new - k) < rtol * k_new:
            k = k_new
            break
        k = k_new
    a = scale * np.mean(np.exp(k * lx)) ** (1.0 / k)
    return float(a), float(k)


_FITTERS = {"wasp": _fit_wasp, "ls": _fit_ls, "mle": _fit_mle}


def _fit_one(values: np.ndarray, method: str) -> WeibullFit:
    values = drop_nan(values)
    positive = values[values > 0]
    # too few or (nearly) constant values: there is no distribution to fit
    if positive.size < 3 or np.ptp(np.log(positive)) < 1e-6:
        return WeibullFit(np.nan, np.nan)
    return WeibullFit(*_FITTERS[method](values))


def weibull_fit(wspd, method: str = "wasp"):
    """Fit a Weibull distribution to wind speed data.

    Args:
        wspd: Wind speed as array, Series or DataFrame (one fit per column). NaN is ignored.
        method: ``"wasp"`` (energy conserving, as in WAsP), ``"ls"`` (least squares on the
            linearised CDF) or ``"mle"`` (maximum likelihood). Case does not matter.

    Returns:
        A `WeibullFit` for 1D input. For a DataFrame or 2D array a DataFrame with
        the columns ``A``, ``k`` and ``mean`` (one row per input column).

    Example:
        >>> fit = weibull_fit(np.random.default_rng(1).weibull(2.0, 20000) * 8.0)
        >>> round(fit.A), round(fit.k)
        (8, 2)
    """
    method = method.lower()
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if isinstance(wspd, pd.DataFrame):
        names, arr = list(wspd.columns), wspd.to_numpy(dtype=float)
    else:
        arr = as_float_array(wspd)
        if arr.ndim == 1:
            return _fit_one(arr, method)
        names = list(range(arr.shape[1]))
    rows = []
    for i in range(arr.shape[1]):
        fit = _fit_one(arr[:, i], method)
        rows.append({"A": fit.A, "k": fit.k, "mean": fit.mean if np.isfinite(fit.k) else np.nan})
    return pd.DataFrame(rows, index=pd.Index(names, name="column"))


def speed_histogram(wspd, bin_width: float = 1.0, max_speed: float | None = None, normalize: bool = True):
    """Wind speed histogram with bins centred on multiples of ``bin_width`` (0, 1, 2, ... m/s).

    Args:
        wspd: Wind speed as array, Series or DataFrame (one column per input column).
        bin_width: Bin width in m/s.
        max_speed: Centre of the last bin. Default is the maximum of the data.
        normalize: Return the fraction of valid samples per bin (sums to 1) instead of counts.

    Returns:
        Series (1D input) or DataFrame indexed by the bin centre.
    """
    frame = wspd.to_frame() if isinstance(wspd, pd.Series) else pd.DataFrame(wspd)
    values_all = frame.to_numpy(dtype=float)
    if not np.isfinite(values_all).any():
        raise ValueError("no valid wind speed values")
    if max_speed is None:
        max_speed = float(np.nanmax(values_all))
    n_bins = int(np.floor(max_speed / bin_width + 0.5)) + 1
    centres = np.arange(n_bins) * bin_width
    edges = np.append(centres - bin_width / 2.0, centres[-1] + bin_width / 2.0)
    out = {}
    for col in frame.columns:
        values = drop_nan(frame[col].to_numpy(dtype=float))
        counts, _ = np.histogram(values, bins=edges)
        out[col] = counts / values.size if normalize and values.size else counts.astype(float)
    result = pd.DataFrame(out, index=pd.Index(centres, name="ws_bin"))
    if isinstance(wspd, pd.Series) or np.ndim(wspd) == 1:
        return result.iloc[:, 0].rename(getattr(wspd, "name", None))
    return result


def power_density(wspd, rho=1.225):
    """Mean wind power density ``mean(0.5 * rho * v³)`` in W/m².

    ``rho`` can be a constant or a time series of air density aligned with ``wspd``.
    """
    if not isinstance(wspd, (pd.Series, pd.DataFrame)):
        wspd = as_float_array(wspd)
    p = 0.5 * rho * wspd**3
    if isinstance(p, (pd.Series, pd.DataFrame)):
        return p.mean()
    return per_column(p, lambda x: float(np.mean(x)) if x.size else np.nan)


def frequency_table(
    wspd,
    wdir,
    bin_width: float = 1.0,
    max_speed: float | None = None,
    n_sectors: int = 12,
    normalize: str | None = "total",
) -> pd.DataFrame:
    """Joint frequency table of wind speed and direction (the table behind a wind rose).

    Speed bins are centred on multiples of ``bin_width`` (0, 1, 2, ... m/s), sector 0 is
    centred on north. Only rows where both speed and direction are valid are counted.

    Args:
        wspd: Wind speed.
        wdir: Wind direction, same length.
        bin_width: Speed bin width in m/s.
        max_speed: Centre of the last speed bin. Default is the maximum of the data.
            Higher speeds are counted in the last bin, so no sample is lost.
        n_sectors: Number of direction sectors.
        normalize: ``"total"`` (all cells sum to 1), ``"sector"`` (each sector column sums to 1,
            as in a WAsP TAB file) or None (counts).

    Returns:
        DataFrame with the speed bin centres as index (``ws_bin``) and the sector centres as
        columns (``sector``).
    """
    v = np.asarray(wspd, dtype=float)
    d = np.asarray(wdir, dtype=float)
    if v.shape != d.shape:
        raise ValueError("wspd and wdir must have the same length")
    valid = np.isfinite(v) & np.isfinite(d)
    if not valid.any():
        raise ValueError("no valid pairs of wind speed and direction")
    v, d = v[valid], d[valid]
    if max_speed is None:
        max_speed = float(v.max())
    n_bins = int(np.floor(max_speed / bin_width + 0.5)) + 1
    speed_bin = np.clip(np.floor(np.clip(v, 0.0, None) / bin_width + 0.5).astype(int), 0, n_bins - 1)
    sector = np.asarray(sector_index(d, n_sectors), dtype=int)
    counts = np.zeros((n_bins, n_sectors))
    np.add.at(counts, (speed_bin, sector), 1.0)
    if normalize == "total":
        counts = counts / counts.sum()
    elif normalize == "sector":
        with np.errstate(invalid="ignore", divide="ignore"):
            counts = counts / counts.sum(axis=0, keepdims=True)
        counts = np.nan_to_num(counts)
    elif normalize is not None:
        raise ValueError("normalize must be 'total', 'sector' or None")
    return pd.DataFrame(
        counts,
        index=pd.Index(np.arange(n_bins) * bin_width, name="ws_bin"),
        columns=pd.Index(sector_centres(n_sectors), name="sector"),
    )


def weibull_by_sector(wspd, wdir, n_sectors: int = 12, method: str = "wasp") -> pd.DataFrame:
    """Weibull fit per direction sector, plus the sector frequency.

    Returns:
        DataFrame indexed by the sector centre with ``frequency``, ``A``, ``k``, ``mean`` and
        ``count``. Together this is the content of a WAsP observed wind climate.
    """
    v = np.asarray(wspd, dtype=float)
    d = np.asarray(wdir, dtype=float)
    valid = np.isfinite(v) & np.isfinite(d)
    v, d = v[valid], d[valid]
    sector = np.asarray(sector_index(d, n_sectors), dtype=int)
    rows = []
    for i in range(n_sectors):
        values = v[sector == i]
        fit = weibull_fit(values, method) if values.size else WeibullFit(np.nan, np.nan)
        rows.append(
            {
                "frequency": values.size / max(v.size, 1),
                "A": fit.A,
                "k": fit.k,
                "mean": fit.mean if np.isfinite(fit.k) else np.nan,
                "count": values.size,
            }
        )
    return pd.DataFrame(rows, index=pd.Index(sector_centres(n_sectors), name="sector"))
