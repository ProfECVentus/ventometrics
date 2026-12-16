"""Measurement sector and terrain assessment for power performance tests.

IEC 61400-12-5:2022 (clause 6 obstacles and neighbouring turbines, clause 9 terrain). The
disturbed sector formula is the same as in Annex A of IEC 61400-12-1 Ed. 1 (2005) and Ed. 2
(2017).

Positions are ``(x, y)`` in metres in a projected coordinate system. Bearings are clockwise
from grid north. Sectors are ``(start, end)`` and may wrap through north.

Measurement sector:
    `disturbed_sector`, `measurement_sector`, `equivalent_diameter`,
    `obstacle_relevance`.

Terrain:
    `terrain_limits` (Table 5 of IEC 61400-12-5), `plane_fit`,
    `steepest_slope`, `terrain_assessment`, `elevation_at`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "bearing",
    "distance",
    "disturbed_width",
    "disturbed_sector",
    "excluded_to_valid",
    "measurement_sector",
    "equivalent_diameter",
    "obstacle_relevance",
    "terrain_limits",
    "plane_fit",
    "steepest_slope",
    "elevation_at",
    "terrain_assessment",
]


def bearing(frm, to) -> float:
    """Direction of point ``to`` seen from ``frm``, degrees clockwise from grid north."""
    return float(np.degrees(np.arctan2(to[0] - frm[0], to[1] - frm[1])) % 360.0)


def distance(a, b) -> float:
    """Horizontal distance between two points in m."""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def disturbed_width(l_over_d: float) -> float:
    """Width of the disturbed sector in degrees: ``1.3 arctan(2.5 D/L + 0.15) + 10`` (arctan in degrees).

    Zero for ``L/D > 20``. Below ``L/D = 2`` the standard gives no curve: the formula value is
    returned anyway, check such cases by hand.
    """
    if l_over_d > 20:
        return 0.0
    return float(1.3 * np.degrees(np.arctan(2.5 / l_over_d + 0.15)) + 10.0)


def disturbed_sector(affected, source, diameter: float) -> dict:
    """Disturbed sector at position ``affected`` caused by a wake source of size ``diameter``.

    Returns:
        Dict with ``distance``, ``l_over_d``, ``centre``, ``width``, ``start`` and ``end``
        (NaN if the width is zero).
    """
    dist = distance(affected, source)
    centre = bearing(affected, source)
    width = disturbed_width(dist / diameter)
    return {
        "distance": dist,
        "l_over_d": dist / diameter,
        "centre": centre,
        "width": width,
        "start": (centre - width / 2.0) % 360.0 if width > 0 else np.nan,
        "end": (centre + width / 2.0) % 360.0 if width > 0 else np.nan,
    }


def _arc(start: float, end: float) -> list[tuple[float, float]]:
    a, b = start % 360.0, end % 360.0
    return [(a, b)] if a <= b else [(a, 360.0), (0.0, b)]


def excluded_to_valid(excluded) -> list[tuple[float, float]]:
    """Valid sectors from a list of excluded ``(start, end)`` arcs.

    A valid sector through north is returned in one piece, for example ``(337.4, 70.4)``.
    """
    pieces = sorted(iv for s, e in excluded for iv in _arc(s, e))
    merged: list[tuple[float, float]] = []
    for s, e in pieces:
        if merged and s <= merged[-1][1] + 1e-12:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    valid, last = [], 0.0
    for s, e in merged:
        if s > last + 1e-12:
            valid.append((last, s))
        last = max(last, e)
    if last < 360.0 - 1e-12:
        valid.append((last, 360.0))
    if len(valid) > 1 and valid[0][0] == 0.0 and valid[-1][1] == 360.0:
        valid = [(valid[-1][0], valid[0][1])] + valid[1:-1]
    return valid


def _inside(sectors, direction: float, margin: float = 0.0) -> bool:
    for a, b in sectors:
        width = (b - a) % 360.0 or 360.0
        if (direction - (a - margin)) % 360.0 <= width + 2 * margin:
            return True
    return False


def equivalent_diameter(height: float, width: float) -> float:
    """Equivalent rotor diameter of an obstacle (Eq. 1): ``2 lh lw / (lh + lw)``."""
    return 2.0 * height * width / (height + width)


def obstacle_relevance(
    position,
    obstacle,
    height: float,
    l_test: float,
    hub_height: float,
    diameter: float,
    preliminary,
    margin: float = 40.0,
):
    """Relevance of an obstacle for one position (Table 3 of IEC 61400-12-5).

    Args:
        position: Evaluated position (turbine or measurement mast).
        obstacle: Obstacle position.
        height: Obstacle height in m.
        l_test: Distance turbine to measurement mast in m.
        hub_height, diameter: Turbine under test.
        preliminary: Preliminary measurement sector(s) from the turbines.
        margin: Directions closer than this to the preliminary sector count as inside.

    Returns:
        ``(relevant, reason)``.
    """
    base = hub_height - 0.5 * diameter
    r = distance(position, obstacle)
    if r < 2 * l_test:
        limit, zone = base / 3.0, "< 2L, 360°"
    elif r >= 16 * l_test:
        return False, ">= 16L: outside Table 3"
    else:
        if not _inside(preliminary, bearing(position, obstacle), margin):
            return False, f"outside the preliminary sector by {margin:g}° or more"
        if r < 4 * l_test:
            limit, zone = 2 * base / 3.0, "[2L, 4L)"
        elif r < 8 * l_test:
            limit, zone = base, "[4L, 8L)"
        else:
            limit, zone = 4 * base / 3.0, "[8L, 16L)"
    return height >= limit, f"{zone}: height {height:g} m, limit {limit:.2f} m"


def measurement_sector(
    turbine, wme, diameter: float, hub_height: float, neighbours=None, obstacles=None, margin: float = 40.0
) -> dict:
    """Measurement sector from operating turbines and obstacles (clause 6.1 of IEC 61400-12-5).

    Args:
        turbine, wme: Positions of the turbine under test and the wind measurement equipment.
        diameter, hub_height: Turbine under test.
        neighbours: DataFrame of operating neighbouring turbines with ``x``, ``y`` and ``diameter``.
        obstacles: DataFrame with ``x``, ``y``, ``height``, ``width`` (projected width).

    Returns:
        Dict with ``turbines`` and ``obstacles`` (tables of all disturbed sectors), ``preliminary``
        and ``final`` (lists of valid sectors).
    """
    rows = [{"source": "turbine under test", "affected": "wme", **disturbed_sector(wme, turbine, diameter)}]
    if neighbours is not None:
        for name, n in neighbours.iterrows():
            for label, pos in (("wme", wme), ("turbine", turbine)):
                rows.append(
                    {"source": name, "affected": label, **disturbed_sector(pos, (n["x"], n["y"]), n["diameter"])}
                )
    wt = pd.DataFrame(rows)
    excluded = [(r["start"], r["end"]) for _, r in wt.iterrows() if r["width"] > 0]
    preliminary = excluded_to_valid(excluded)

    l_test = distance(turbine, wme)
    orows = []
    if obstacles is not None:
        for name, o in obstacles.iterrows():
            de = equivalent_diameter(o["height"], o["width"])
            for label, pos in (("turbine", turbine), ("wme", wme)):
                relevant, reason = obstacle_relevance(
                    pos, (o["x"], o["y"]), o["height"], l_test, hub_height, diameter, preliminary, margin
                )
                sector = disturbed_sector(pos, (o["x"], o["y"]), de)
                if not relevant:
                    sector.update(width=0.0, start=np.nan, end=np.nan)
                orows.append(
                    {"source": name, "affected": label, "de": de, "relevant": relevant, "reason": reason, **sector}
                )
    ob = pd.DataFrame(orows)
    if len(ob):
        excluded += [(r["start"], r["end"]) for _, r in ob.iterrows() if r["width"] > 0]
    return {"turbines": wt, "obstacles": ob, "preliminary": preliminary, "final": excluded_to_valid(excluded)}


# ---- terrain -----------------------------------------------------------------------------


def terrain_limits(hub_height: float, diameter: float) -> list[dict]:
    """Rows of Table 5 of IEC 61400-12-5:2022 with limits built from ``H - 0.5 D``.

    Each row: ``zone``, ``r_min`` and ``r_max`` (multiples of L), ``part`` (``"all"``,
    ``"inside"`` or ``"outside"`` the measurement sector), ``method`` (``"plane"`` or
    ``"line"``), ``slope_limit`` (%) and ``variation_limit`` (m or None).
    """
    base = hub_height - 0.5 * diameter
    return [
        {
            "zone": "< 2L",
            "r_min": 0,
            "r_max": 2,
            "part": "all",
            "method": "plane",
            "slope_limit": 3.0,
            "variation_limit": base / 3.0,
        },
        {
            "zone": "[2L, 4L)",
            "r_min": 2,
            "r_max": 4,
            "part": "inside",
            "method": "plane",
            "slope_limit": 5.0,
            "variation_limit": 2 * base / 3.0,
        },
        {
            "zone": "[2L, 4L)",
            "r_min": 2,
            "r_max": 4,
            "part": "outside",
            "method": "line",
            "slope_limit": 10.0,
            "variation_limit": None,
        },
        {
            "zone": "[4L, 8L)",
            "r_min": 4,
            "r_max": 8,
            "part": "inside",
            "method": "plane",
            "slope_limit": 10.0,
            "variation_limit": base,
        },
        {
            "zone": "[8L, 16L)",
            "r_min": 8,
            "r_max": 16,
            "part": "inside",
            "method": "line",
            "slope_limit": 10.0,
            "variation_limit": None,
        },
    ]


def plane_fit(dx, dy, dz) -> dict:
    """Least squares plane through the tower base, ``dz = a dx + b dy`` (no constant).

    Returns:
        Dict with ``slope`` (%), ``variation`` (largest absolute deviation from the plane, m),
        ``above`` and ``below`` (largest positive and negative deviation).
    """
    design = np.c_[np.asarray(dx, dtype=float), np.asarray(dy, dtype=float)]
    z = np.asarray(dz, dtype=float)
    coef, *_ = np.linalg.lstsq(design, z, rcond=None)
    res = z - design @ coef
    return {
        "slope": float(100.0 * np.hypot(*coef)),
        "variation": float(np.abs(res).max()),
        "above": float(res.max()),
        "below": float(res.min()),
    }


def steepest_slope(r, dz) -> tuple[float, int]:
    """Largest ``|z0 - zi| / di`` in % between the tower base and the terrain points, and its index."""
    s = np.abs(np.asarray(dz, dtype=float)) / np.asarray(r, dtype=float)
    k = int(np.argmax(s))
    return float(100.0 * s[k]), k


def elevation_at(x, y, z, x0: float, y0: float) -> float:
    """Elevation at ``(x0, y0)``: the node value, bilinear interpolation in a regular grid, or
    inverse distance weighting of the four nearest points."""
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    hit = (x == x0) & (y == y0)
    if hit.any():
        return float(z[hit][0])
    xs, ys = np.unique(x), np.unique(y)
    if xs.size * ys.size == x.size and xs[0] <= x0 <= xs[-1] and ys[0] <= y0 <= ys[-1]:
        grid = pd.DataFrame({"x": x, "y": y, "z": z}).pivot(index="y", columns="x", values="z")
        i = min(np.searchsorted(xs, x0) - 1, xs.size - 2)
        j = min(np.searchsorted(ys, y0) - 1, ys.size - 2)
        x1, x2, y1, y2 = xs[i], xs[i + 1], ys[j], ys[j + 1]
        tx, ty = (x0 - x1) / (x2 - x1), (y0 - y1) / (y2 - y1)
        return float(
            grid.loc[y1, x1] * (1 - tx) * (1 - ty)
            + grid.loc[y1, x2] * tx * (1 - ty)
            + grid.loc[y2, x1] * (1 - tx) * ty
            + grid.loc[y2, x2] * tx * ty
        )
    r = np.hypot(x - x0, y - y0)
    k = np.argsort(r)[:4]
    w = 1.0 / r[k] ** 2
    return float(np.sum(w * z[k]) / w.sum())


def terrain_assessment(
    x,
    y,
    z,
    centre,
    z0: float,
    l_test: float,
    sector,
    hub_height: float,
    diameter: float,
    limits=None,
    zone_edge: str = "node",
    grid_spacing: float | None = None,
) -> tuple[pd.DataFrame, str]:
    """Terrain assessment around one position (turbine or measurement mast).

    Args:
        x, y, z: Terrain points (DTM), 30 m resolution or finer.
        centre: Evaluated position, ``z0`` its tower base elevation.
        l_test: Distance turbine to measurement mast.
        sector: Measurement sector ``(start, end)``.
        limits: Rows like `terrain_limits` (default: IEC 61400-12-5:2022 Table 5).
        zone_edge: ``"node"`` counts terrain points inside a zone (literal reading of Table 5).
            ``"cell"`` counts grid cells touching a zone (radial limits widened by half the grid
            spacing, sector edges by the angle of half a cell diagonal), as some commercial tools do.
        grid_spacing: Needed for ``zone_edge="cell"``.

    Returns:
        ``(table, "Flat" or "Complex")``. The table has one row per limit with ``points``,
        ``slope``, ``variation``, the limits and ``slope_ok`` / ``variation_ok``.
    """
    dx = np.asarray(x, dtype=float) - centre[0]
    dy = np.asarray(y, dtype=float) - centre[1]
    dz = np.asarray(z, dtype=float) - z0
    r = np.hypot(dx, dy)
    brg = np.degrees(np.arctan2(dx, dy)) % 360.0
    a0, a1 = sector
    width = (a1 - a0) % 360.0 or 360.0
    if zone_edge == "cell":
        if grid_spacing is None:
            raise ValueError("zone_edge='cell' needs grid_spacing")
        h = grid_spacing / 2.0
        tol = np.degrees(np.arctan(h * np.sqrt(2.0) / np.maximum(r, 1.0)))
        inside = ((brg - (a0 - tol)) % 360.0) <= width + 2 * tol
        outside = ~(((brg - (a0 + tol)) % 360.0) < width - 2 * tol)
    elif zone_edge == "node":
        h = 0.0
        inside = ((brg - a0) % 360.0) < width
        outside = ~inside
    else:
        raise ValueError("zone_edge must be 'node' or 'cell'")
    rows = []
    for lim in limits or terrain_limits(hub_height, diameter):
        m = (r >= max(lim["r_min"] * l_test - h, 0.0)) & (r < lim["r_max"] * l_test + h)
        if lim["part"] == "inside":
            m &= inside
        elif lim["part"] == "outside":
            m &= outside
        row = {**lim, "points": int(m.sum())}
        if lim["method"] == "plane":
            fit = plane_fit(dx[m], dy[m], dz[m])
            row.update(slope=fit["slope"], variation=fit["variation"])
        else:
            mm = m & (r > 0)
            row.update(slope=steepest_slope(r[mm], dz[mm])[0], variation=np.nan)
        row["slope_ok"] = row["slope"] < lim["slope_limit"]
        row["variation_ok"] = (
            True if lim["variation_limit"] is None else bool(row["variation"] < lim["variation_limit"])
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    flat = bool(table["slope_ok"].all() and table["variation_ok"].all())
    return table, "Flat" if flat else "Complex"
