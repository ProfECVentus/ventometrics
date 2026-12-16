# Site, obstacles and terrain (IEC 61400-12-5)

Before a power performance test: which directions can be used (measurement sector), and is
the terrain flat enough to do without a site calibration.

Positions are `(x, y)` in metres in a projected coordinate system (for example UTM).
Bearings are clockwise from grid north. Sectors are `(start, end)` and may wrap through
north.

```python
import numpy as np
import pandas as pd
from ventometrics import site

turbine = (699325.0, 4277555.0)
mast = (699602.0, 4277395.0)
neighbours = pd.DataFrame(
    {"x": [698942.0, 699975.0, 700270.0], "y": [4277723.0, 4277297.0, 4277103.0], "diameter": [132.0, 132.0, 132.0]},
    index=["WT6", "WT8", "WT9"],
)
obstacles = pd.DataFrame({"x": [699332.0], "y": [4277526.0], "height": [6.5], "width": [10.0]}, index=["barn"])
```

## Measurement sector

The disturbed sector behind a wake source of diameter D at distance L has the width
$1.3 \arctan(2.5 D/L + 0.15) + 10$ degrees (Figure 1, the same formula as Annex A of
IEC 61400-12-1 2005 and 2017), and is zero above L/D = 20.

`site.measurement_sector` follows clause 6.1: first the operating turbines (the turbine under
test at the mast, every neighbour at the mast and at the turbine), which gives the
preliminary sector. Then the obstacles: equivalent diameter (Eq. 1), relevance after Table 3
for each position, and their disturbed sectors, which gives the final measurement sector.

```python
res = site.measurement_sector(
    turbine, mast, diameter=132.0, hub_height=84.0, neighbours=neighbours, obstacles=obstacles
)
res["preliminary"]  # list of (start, end)
res["final"]
res["turbines"]  # every disturbed sector with distance, L/D, centre and width
res["obstacles"]  # equivalent diameter, relevant yes / no and why
```

The building blocks are available on their own: `site.disturbed_sector`,
`site.disturbed_width`, `site.equivalent_diameter`, `site.obstacle_relevance` and
`site.excluded_to_valid` (valid sectors from a list of excluded arcs).

## Terrain assessment

`site.terrain_assessment` evaluates the limits of Table 5 of IEC 61400-12-5 around one
position (turbine or mast) from a digital terrain model given as x, y, z points (30 m
resolution or finer):

- Zones up to 2L, 4L, 8L and 16L (L = distance turbine to mast), all directions or inside /
  outside the measurement sector.
- Slope of a least squares plane through the tower base and the largest deviation of the
  terrain from that plane, or the steepest line from the tower base, depending on the row.
- Result "Flat" if every limit is kept, otherwise "Complex". A site calibration is needed
  unless both positions are flat.

```python
g = np.arange(-6000.0, 6030.0, 30.0)
xx, yy = np.meshgrid(g, g)
zz = 300 + 0.01 * xx + 25 * np.exp(-((xx - 500) ** 2 + (yy - 400) ** 2) / 300.0**2)  # gentle slope and a hill
x, y, z = (a.ravel() + o for a, o in ((xx, turbine[0]), (yy, turbine[1]), (zz, 0.0)))

l_test = site.distance(turbine, mast)
z0 = site.elevation_at(x, y, z, *turbine)
table, verdict = site.terrain_assessment(
    x, y, z, turbine, z0, l_test, sector=(340.0, 60.0), hub_height=84.0, diameter=132.0
)
verdict
```

Edge convention: with the default `zone_edge="node"` a terrain point belongs to a zone if it
lies inside it (the literal reading of Table 5). `zone_edge="cell"` counts every grid cell
that touches a zone, as some commercial tools do; it needs `grid_spacing`.

For the 2005 and 2017 editions of IEC 61400-12-1, pass the limits of their Annex B as
`limits`, a list of rows with the same keys as `site.terrain_limits` returns.
