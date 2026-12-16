"""Quick overview statistics of a data set."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .direction import mean_direction, std_direction

__all__ = ["basic_stats"]


def basic_stats(data, direction_columns=None) -> pd.DataFrame:
    """Overview per column: count, missing, mean, standard deviation, minimum, median and maximum.

    Args:
        data: Series, DataFrame or 2D array.
        direction_columns: Names of wind direction columns. For these the mean is the vector
            mean and the standard deviation the Yamartino value, because an arithmetic mean
            of directions is meaningless (the mean of 350° and 10° is not 180°).

    Returns:
        DataFrame with one row per column.

    Example:
        >>> basic_stats(pd.Series([1.0, 2.0, np.nan], name="ws")).loc["ws", ["count", "missing", "mean"]].tolist()
        [2.0, 1.0, 1.5]
    """
    frame = data.to_frame() if isinstance(data, pd.Series) else pd.DataFrame(data)
    directions = set(direction_columns or [])
    unknown = directions - set(frame.columns)
    if unknown:
        raise ValueError(f"direction columns not in data: {sorted(unknown)}")
    rows = {}
    for col in frame.columns:
        values = frame[col].astype(float)
        valid = values.dropna()
        row = {
            "count": float(valid.size),
            "missing": float(values.size - valid.size),
            "mean": valid.mean() if valid.size else np.nan,
            "std": valid.std() if valid.size > 1 else np.nan,
            "min": valid.min() if valid.size else np.nan,
            "median": valid.median() if valid.size else np.nan,
            "max": valid.max() if valid.size else np.nan,
        }
        if col in directions:
            row.update(mean=mean_direction(valid.to_numpy()), std=std_direction(valid.to_numpy()))
            row.update(min=np.nan, median=np.nan, max=np.nan)
        rows[col] = row
    return pd.DataFrame.from_dict(rows, orient="index")
