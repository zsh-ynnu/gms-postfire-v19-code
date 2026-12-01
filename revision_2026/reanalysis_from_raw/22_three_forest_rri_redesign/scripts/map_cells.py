"""Define the fixed regional map support: burned forest cells on the 1 km grid.

A cell enters the map support when, for some fire year Y in 2003-2017,
  forest share in Y-1 >= 0.80,
  the dominant target type (EBF/DBF/MF) covers >= 0.80 of the cell in Y-1,
  burned share in Y >= 0.50,
  NPP is valid in Y-1 and Y+1..Y+5 for at least 90 % of the forest area.
The first qualifying year defines Y; later qualifying years are ignored so every
cell appears once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = gk.RUN
G1K = RUN / "03_grids" / "grid1k"
OUT = RUN / "03_grids"
YEARS = list(range(2001, 2023))
FIRE_YEARS = list(range(2003, 2018))
FOREST_MIN = 0.80
TYPE_MIN = 0.80
BURN_MIN = 0.50
COV_MIN = 0.90
TYPE_CODE = {2: 2, 4: 4, 5: 5}


def band(path: Path, year: int) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(YEARS.index(year) + 1)


def main() -> int:
    forest = {y: band(G1K / "1km_forest_frac.tif", y) for y in range(2002, 2018)}
    types = {t: {y: band(G1K / f"1km_f{t}.tif", y) for y in range(2002, 2018)}
             for t in TYPE_CODE}
    burn = {y: band(G1K / "1km_burn_frac.tif", y) for y in FIRE_YEARS}
    cov = {y: band(G1K / "1km_nppcov_forest.tif", y) for y in range(2001, 2023)}

    rows = []
    taken = np.zeros((gk.GRID1K["height"], gk.GRID1K["width"]), dtype=bool)
    for y in FIRE_YEARS:
        f = forest[y - 1] / 100.0
        t2, t4, t5 = (types[t][y - 1] / 100.0 for t in TYPE_CODE)
        dom = np.argmax(np.stack([t2, t4, t5]), axis=0)
        dom_type = np.choose(dom, [2, 4, 5])
        dom_frac = np.max(np.stack([t2, t4, t5]), axis=0)
        b = burn[y] / 100.0
        valid = np.minimum.reduce([cov[yy] for yy in [y - 1] + [y + k for k in range(1, 6)]]) / 100.0
        sel = ((f >= FOREST_MIN) & (dom_frac >= TYPE_MIN) & (b >= BURN_MIN) &
               (valid >= COV_MIN) & (~taken))
        rr, cc = np.nonzero(sel)
        if len(rr) == 0:
            continue
        rows.append(pd.DataFrame(dict(cell_row=rr, cell_col=cc, fire_year=y,
                                      forest_type_pre=dom_type[rr, cc],
                                      forest_frac=f[rr, cc], type_frac=dom_frac[rr, cc],
                                      burn_frac=b[rr, cc], npp_cov=valid[rr, cc])))
        taken[rr, cc] = True
        print(f"{y}: {len(rr)} cells", flush=True)

    cells = pd.concat(rows, ignore_index=True)
    cells["cell_id"] = cells.cell_row.astype(str) + "_" + cells.cell_col.astype(str)
    cells.to_parquet(OUT / "map_cells_1k.parquet", index=False)
    summary = dict(cells=int(len(cells)), by_year=cells.fire_year.value_counts().sort_index().to_dict(),
                   by_type=cells.forest_type_pre.value_counts().to_dict(),
                   thresholds=dict(forest=FOREST_MIN, type=TYPE_MIN, burn=BURN_MIN, cov=COV_MIN))
    (OUT / "map_cells_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
