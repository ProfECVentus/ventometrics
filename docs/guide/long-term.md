# Long term correlation (MCP)

A short measurement (target) is related to a long reference series (reanalysis, a long term
mast) over their concurrent period. The relation is then applied to the whole reference to
estimate the long term wind at the site.

```python
import numpy as np
import pandas as pd
import ventometrics as vm
from ventometrics import mcp

rng = np.random.default_rng(12)
idx = pd.date_range("2010-01-01", "2025-12-31 23:00", freq="1h")
ref = pd.Series(2.0 + rng.weibull(2.0, len(idx)) * 7.0, index=idx, name="ref")
ref_dir = pd.Series(rng.uniform(0, 360, len(idx)), index=idx, name="ref_dir")
target = (1.1 * ref + 0.3 + rng.normal(0, 0.8, len(idx))).where(idx >= "2025-01-01").rename("target")
```

## Methods

| Method | Mapping | When to use |
|---|---|---|
| `"ols"` | Least squares regression of target on reference | Good correlation, the classic |
| `"orthogonal"` | Total least squares, symmetric in both series | Weaker correlation: OLS flattens the slope |
| `"variance_ratio"` | Slope = ratio of standard deviations, line through the means | Keeps the variance of the target, important for energy (v³) |
| `"speed_ratio"` | Line through the origin, slope = ratio of the means | Simple check |
| `"speed_sort"` | Line through the sorted values of both series | Maps the distribution rather than the time series |

`mcp.fit_linear(ref, target, method)` fits one relation on the concurrent values.
`mcp.fit_multiple(refs, target)` fits a multiple regression on several references, for
example several reanalysis nodes.

## The full workflow

`mcp.correlate` averages both series to a common period with a minimum coverage, fits the
relation overall and, with `ref_dir`, per direction sector. Sectors with too few pairs fall
back to the overall relation (column `fallback`). With `target_dir` the mean veer per sector
is stored as well.

```python
model = mcp.correlate(
    ref, target, method="orthogonal", period="1D", min_coverage=0.8, ref_dir=ref_dir, n_sectors=12, min_pairs=10
)
model.overall  # slope, offset, n, r2
model.sectors  # slope, offset, n, r2, fallback, veer per sector
```

`mcp.synthesize` applies the model to the whole reference. With `target` the measured
values replace the prediction where they exist.

```python
long_term = mcp.synthesize(model, ref, ref_dir)
long_term_mean = vm.momm(long_term)
combined = mcp.synthesize(model, ref, ref_dir, target=target)
```

!!! note "Averaging period"
    The model is applied to the reference averaged to the same period. A daily model
    therefore gives a daily long term series. Choose the period by the correlation you need:
    hourly keeps the most pairs, daily and weekly correlate better.
