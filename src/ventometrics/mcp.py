"""Long term correlation (measure, correlate, predict).

A short measurement (target) is related to a long reference series (reanalysis, a long term
mast) over their concurrent period. The relation is then applied to the whole reference
series to estimate the long term wind at the measurement site.

Workflow::

    model = mcp.correlate(ref, target, method="orthogonal", period="1D", min_coverage=0.8,
                          ref_dir=ref_dir, n_sectors=12)
    model.sectors                       # slope, offset, n, r2 per sector
    long_term = mcp.synthesize(model, ref_long, ref_dir_long)

Methods for the mapping from reference to target speed:

- ``"ols"``: Ordinary least squares regression of target on reference.
- ``"orthogonal"``: Orthogonal (total least squares) regression. Treats both series as
  uncertain and is symmetric, so it does not flatten the slope like OLS does when the
  correlation is weak.
- ``"variance_ratio"``: Slope = ratio of the standard deviations, line through the means.
  Keeps the variance of the target, which matters for the energy (v³).
- ``"speed_ratio"``: Line through the origin with slope = ratio of the means.
- ``"speed_sort"``: Both series are sorted independently and a straight line is fitted to the
  sorted pairs, so the distribution of the target is mapped rather than its time series.

For several reference series at once see `fit_multiple`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .direction import direction_difference, mean_direction, sector_centres, sector_index
from .timeseries import resample

__all__ = [
    "METHODS",
    "LinearRelation",
    "MultipleLinearRelation",
    "MCPModel",
    "fit_linear",
    "fit_multiple",
    "correlate",
    "synthesize",
]

METHODS = ("ols", "orthogonal", "variance_ratio", "speed_ratio", "speed_sort")


@dataclass(frozen=True)
class LinearRelation:
    """``target = slope * reference + offset`` with its fit statistics."""

    slope: float
    offset: float
    method: str
    n: int
    r2: float

    def predict(self, ref):
        """Apply the relation. Negative results are set to 0 (wind speed cannot be negative)."""
        if not isinstance(ref, (pd.Series, pd.DataFrame)):
            ref = np.asarray(ref, dtype=float)
        result = self.slope * ref + self.offset
        if isinstance(result, (pd.Series, pd.DataFrame)):
            return result.clip(lower=0.0)
        return np.clip(np.asarray(result, dtype=float), 0.0, None)


def _pairs(ref, target, min_speed: float | None) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(ref, pd.Series) and isinstance(target, pd.Series):
        df = pd.concat([ref.rename("x"), target.rename("y")], axis=1, join="inner").dropna()
        x, y = df["x"].to_numpy(dtype=float), df["y"].to_numpy(dtype=float)
    else:
        x, y = np.asarray(ref, dtype=float), np.asarray(target, dtype=float)
        if x.shape != y.shape:
            raise ValueError("ref and target must have the same length")
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
    if min_speed is not None:
        ok = (x >= min_speed) & (y >= min_speed)
        x, y = x[ok], y[ok]
    return x, y


def _line(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, float]:
    xm, ym = x.mean(), y.mean()
    if method == "ols":
        slope, offset = np.polyfit(x, y, 1)
        return float(slope), float(offset)
    if method == "speed_ratio":
        return float(ym / xm), 0.0
    if method == "speed_sort":
        slope, offset = np.polyfit(np.sort(x), np.sort(y), 1)
        return float(slope), float(offset)
    sxx, syy = np.var(x), np.var(y)
    sxy = np.mean((x - xm) * (y - ym))
    if method == "variance_ratio":
        slope = np.sign(sxy) * np.sqrt(syy / sxx)
    else:  # orthogonal
        if sxy == 0:
            return np.nan, np.nan
        slope = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4.0 * sxy**2)) / (2.0 * sxy)
    return float(slope), float(ym - slope * xm)


def fit_linear(ref, target, method: str = "ols", min_speed: float | None = None) -> LinearRelation:
    """Fit a straight line from reference to target over their concurrent valid values.

    Args:
        ref, target: Series (aligned on their index) or arrays of equal length.
        method: One of `METHODS`.
        min_speed: Leave out pairs where either speed is below this value (calms correlate badly).

    Returns:
        A `LinearRelation`. ``r2`` is the squared correlation coefficient of the pairs.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    x, y = _pairs(ref, target, min_speed)
    if x.size < 3 or np.ptp(x) == 0:
        raise ValueError("need at least three concurrent pairs with varying reference values")
    slope, offset = _line(x, y, method)
    r2 = float(np.corrcoef(x, y)[0, 1] ** 2) if np.ptp(y) > 0 else np.nan
    return LinearRelation(slope, offset, method, int(x.size), r2)


@dataclass(frozen=True)
class MultipleLinearRelation:
    """``target = intercept + sum(coefficient_i * reference_i)``."""

    coefficients: pd.Series
    intercept: float
    n: int
    r2: float

    def predict(self, refs: pd.DataFrame):
        """Apply the relation to a DataFrame with the same reference columns. Negative results become 0."""
        missing = [c for c in self.coefficients.index if c not in refs.columns]
        if missing:
            raise ValueError(f"reference columns missing: {missing}")
        result = (
            refs[self.coefficients.index].mul(self.coefficients, axis=1).sum(axis=1, min_count=len(self.coefficients))
        )
        return (result + self.intercept).clip(lower=0.0)


def fit_multiple(refs: pd.DataFrame, target: pd.Series, min_speed: float | None = None) -> MultipleLinearRelation:
    """Multiple linear regression of the target on several reference series (least squares).

    Useful with several reanalysis nodes or heights. Rows with any missing value are left out.
    """
    df = pd.concat([refs, target.rename("__target__")], axis=1, join="inner").dropna()
    if min_speed is not None:
        df = df[(df >= min_speed).all(axis=1)]
    if len(df) < refs.shape[1] + 2:
        raise ValueError("not enough concurrent rows for the number of references")
    x = df[refs.columns].to_numpy(dtype=float)
    y = df["__target__"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(y)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    residual = y - design @ coef
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = float(1.0 - np.sum(residual**2) / ss_tot) if ss_tot > 0 else np.nan
    return MultipleLinearRelation(pd.Series(coef[1:], index=refs.columns), float(coef[0]), len(y), r2)


@dataclass
class MCPModel:
    """Result of `correlate`. Use `predict` or `synthesize` to apply it."""

    method: str
    overall: LinearRelation
    period: str | None = None
    min_coverage: float | None = None
    n_sectors: int | None = None
    sectors: pd.DataFrame | None = field(default=None, repr=False)

    def _prepare(self, ref, ref_dir):
        if self.period is not None:
            ref = resample(ref, "mean", self.period, min_coverage=self.min_coverage)
            if ref_dir is not None:
                ref_dir = resample(ref_dir, "mean_dir", self.period, min_coverage=self.min_coverage)
        return ref, ref_dir

    def predict(self, ref: pd.Series, ref_dir: pd.Series | None = None) -> pd.Series:
        """Estimate the target from a reference series (averaged to the model period first).

        A sector model needs ``ref_dir``. Time steps without a valid reference give NaN.
        """
        ref, ref_dir = self._prepare(ref, ref_dir)
        if self.n_sectors is None:
            return self.overall.predict(ref)
        if ref_dir is None:
            raise ValueError("this model was fitted per sector and needs ref_dir")
        ref, ref_dir = ref.align(ref_dir, join="inner")
        sector = sector_index(ref_dir.to_numpy(dtype=float), self.n_sectors)
        valid = np.isfinite(sector)
        idx = np.where(valid, sector, 0).astype(int)
        slope = self.sectors["slope"].to_numpy()[idx]
        offset = self.sectors["offset"].to_numpy()[idx]
        result = np.where(valid, slope * ref.to_numpy(dtype=float) + offset, np.nan)
        return pd.Series(np.clip(result, 0.0, None), index=ref.index, name=ref.name)

    def predict_direction(self, ref_dir: pd.Series) -> pd.Series:
        """Estimate the target direction as reference direction plus the mean veer of its sector."""
        if self.sectors is None or "veer" not in self.sectors or self.sectors["veer"].isna().all():
            raise ValueError("the model has no veer, fit it per sector with target_dir")
        _, ref_dir = self._prepare(ref_dir * 0.0, ref_dir)
        sector = sector_index(ref_dir.to_numpy(dtype=float), self.n_sectors)
        valid = np.isfinite(sector)
        veer = np.nan_to_num(self.sectors["veer"].to_numpy())[np.where(valid, sector, 0).astype(int)]
        result = np.where(valid, (ref_dir.to_numpy(dtype=float) + veer) % 360.0, np.nan)
        return pd.Series(result, index=ref_dir.index, name=ref_dir.name)


def correlate(
    ref: pd.Series,
    target: pd.Series,
    method: str = "ols",
    period: str | None = None,
    min_coverage: float | None = None,
    ref_dir: pd.Series | None = None,
    target_dir: pd.Series | None = None,
    n_sectors: int | None = None,
    min_speed: float | None = None,
    min_pairs: int = 30,
) -> MCPModel:
    """Fit a long term correlation model, optionally averaged and per direction sector.

    Args:
        ref, target: Wind speed series with a DatetimeIndex.
        method: Mapping method, one of `METHODS`.
        period: Averaging period for both series before fitting, for example ``"1h"``,
            ``"1D"`` or ``"1W"``. Longer periods correlate better but leave fewer pairs.
            None uses the data as given.
        min_coverage: Minimum coverage per averaging period (see `ventometrics.resample`).
        ref_dir: Reference wind direction. Needed for ``n_sectors``.
        target_dir: Target wind direction. If given, the mean veer per sector is stored.
        n_sectors: Fit one relation per reference direction sector. None fits one relation.
        min_speed: Leave out pairs where either speed is below this value.
        min_pairs: Sectors with fewer pairs use the overall relation (column ``fallback``).

    Returns:
        An `MCPModel` with the overall relation and, per sector, a table with
        ``slope``, ``offset``, ``n``, ``r2``, ``fallback`` and ``veer``.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if n_sectors is not None and ref_dir is None:
        raise ValueError("n_sectors needs ref_dir")
    if period is not None:
        ref = resample(ref, "mean", period, min_coverage=min_coverage)
        target = resample(target, "mean", period, min_coverage=min_coverage)
        if ref_dir is not None:
            ref_dir = resample(ref_dir, "mean_dir", period, min_coverage=min_coverage)
        if target_dir is not None:
            target_dir = resample(target_dir, "mean_dir", period, min_coverage=min_coverage)

    overall = fit_linear(ref, target, method, min_speed)
    model = MCPModel(method, overall, period, min_coverage, n_sectors)
    if n_sectors is None:
        return model

    df = pd.concat({"x": ref, "y": target, "d": ref_dir}, axis=1, join="inner").dropna()
    if target_dir is not None:
        df = df.join(target_dir.rename("td"), how="left")
    sector = np.asarray(sector_index(df["d"].to_numpy(dtype=float), n_sectors), dtype=int)
    rows = []
    for i in range(n_sectors):
        part = df[sector == i]
        x, y = _pairs(part["x"].to_numpy(), part["y"].to_numpy(), min_speed)
        if x.size >= max(min_pairs, 3) and np.ptp(x) > 0:
            rel = fit_linear(x, y, method)
            row = {"slope": rel.slope, "offset": rel.offset, "n": rel.n, "r2": rel.r2, "fallback": False}
        else:
            row = {"slope": overall.slope, "offset": overall.offset, "n": int(x.size), "r2": np.nan, "fallback": True}
        veer = np.nan
        if target_dir is not None:
            diff = direction_difference(part["td"].dropna(), part.loc[part["td"].notna(), "d"])
            if len(diff):
                veer = direction_difference(mean_direction(diff.to_numpy() % 360.0), 0.0)
        row["veer"] = float(veer)
        rows.append(row)
    model.sectors = pd.DataFrame(rows, index=pd.Index(sector_centres(n_sectors), name="sector"))
    return model


def synthesize(model: MCPModel, ref: pd.Series, ref_dir: pd.Series | None = None, target: pd.Series | None = None):
    """Long term series at the target site.

    The model is applied to the whole reference series. If ``target`` is given, its own
    values (averaged to the model period) replace the prediction wherever they exist, so the
    result is measured data where available and correlated data elsewhere.
    """
    predicted = model.predict(ref, ref_dir)
    if target is None:
        return predicted
    measured = resample(target, "mean", model.period, min_coverage=model.min_coverage) if model.period else target
    return measured.reindex(predicted.index.union(measured.index)).combine_first(predicted).rename(predicted.name)
