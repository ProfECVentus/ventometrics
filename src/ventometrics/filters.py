"""Serial data filtering with a record count per step (IEC 61400-12-1 clause 8 and 9.2).

Filters are applied one after the other. Each step counts only the records rejected among
those left by the previous steps, so no record is counted twice, as the standard and the
MEASNET round robins require.

Example::

    steps = [
        ("outside sector", lambda d: vm.in_sector(d["wd"], 250, 290)),
        ("turbine status", lambda d: d["status"] == 1),
        ("quality", lambda d: (d["ws_min"] > 0) & d["counter"].between(599, 600)),
    ]
    valid, report = vm.filters.serial_filter(df, steps)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["serial_filter", "within"]


def within(values, low: float, high: float, closed: str = "both"):
    """True where ``low <= values <= high`` (``closed="both"``) or ``low <= values < high`` (``"left"``).

    NaN gives False.
    """
    v = np.asarray(values, dtype=float) if not isinstance(values, pd.Series) else values.astype(float)
    if closed == "both":
        return (v >= low) & (v <= high)
    if closed == "left":
        return (v >= low) & (v < high)
    raise ValueError("closed must be 'both' or 'left'")


def serial_filter(data: pd.DataFrame, steps) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply filters one after the other.

    Args:
        data: Records to filter.
        steps: List of ``(name, keep)``. ``keep`` is a function of the remaining DataFrame that
            returns True for the records to keep, or a boolean Series on the original index.

    Returns:
        ``(kept records, report)``. The report has one row per step with ``rejected`` and
        ``remaining``, and a first row ``initial``.
    """
    current = data
    rows = [{"step": "initial", "rejected": 0, "remaining": len(data)}]
    for name, keep in steps:
        mask = keep(current) if callable(keep) else keep.reindex(current.index)
        mask = pd.Series(mask, index=current.index).astype("boolean").fillna(False).astype(bool)
        rejected = int((~mask).sum())
        current = current[mask]
        rows.append({"step": name, "rejected": rejected, "remaining": len(current)})
    return current, pd.DataFrame(rows).set_index("step")
