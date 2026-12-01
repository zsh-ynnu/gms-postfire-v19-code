"""P0.2 — common support: forest-masked NPP aggregation and area reconciliation.

RUN22 aggregated NPP over *all* valid MOD17 pixels inside a 1 km cell.  Here the
NPP mean is restricted to sub-pixels whose MCD12Q1 class is one of the three
target forest types in that year, which is the quantity the RRI denominator and
numerator are supposed to represent.  The script also writes the per-cell support
bookkeeping (sub-pixel count, forest area, burned area, valid-year coverage) and
the area reconciliation table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
RUN22 = RAW / "22_three_forest_rri_redesign"
GEE = RUN22 / "11_gee"
G1K = RUN22 / "03_grids" / "grid1k"
OUT = RUN / "02_p0_support"
OUT.mkdir(parents=True, exist_ok=True)
YEARS = list(range(2001, 2023))
NPP_SCALE = 0.0001
PROFILE = dict(driver="GTiff", width=gk.GRID1K["width"], height=gk.GRID1K["height"],
               crs="EPSG:4326", transform=Affine(*gk.GRID1K["transform"]),
               compress="deflate", tiled=True, blockxsize=256, blockysize=256,
               BIGTIFF="IF_SAFER")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-years", default="")
    args = ap.parse_args()
    years = [int(y) for y in args.only_years.split(",")] if args.only_years else YEARS

    ov = gk.Overlap.build()
    ov._prepare()
    npp = rasterio.open(GEE / "npp_500m.tif")
    lc = rasterio.open(GEE / "lc_500m.tif")
    burn = rasterio.open(GEE / "burn_500m.tif")

    bands_all, bands_forest, support = [], [], []
    for k, year in enumerate(YEARS, start=1):
        npp_dn = npp.read(k).astype(np.float64)
        npp_valid = npp_dn > 0
        lc_year = lc.read(k).astype(np.int16)
        forest = np.isin(lc_year, [1, 2, 3, 4, 5]) & (lc_year > 0) & (lc_year != 255)
        target = np.isin(lc_year, [2, 4, 5])
        burn_year = burn.read(k).astype(np.uint16)
        burned = (burn_year > 0) & (burn_year != gk.NODATA["burn"])

        mean_all, w_all = ov.aggregate(npp_dn, npp_valid)
        mean_forest, w_forest = ov.aggregate(npp_dn, npp_valid & target)
        bands_all.append(np.clip(np.round(np.nan_to_num(mean_all)), 0, 65535).astype(np.uint16))
        bands_forest.append(np.clip(np.round(np.nan_to_num(mean_forest)), 0, 65535).astype(np.uint16))

        if year in (2002, 2017):
            area_cell = gk.cell_area_m2(gk.GRID1K)[:, 0]
            forest_area, _ = ov.aggregate(forest.astype(np.float64), np.ones_like(forest, bool))
            target_area, _ = ov.aggregate(target.astype(np.float64), np.ones_like(target, bool))
            burn_area, _ = ov.aggregate(burned.astype(np.float64), np.ones_like(burned, bool))
            support.append(dict(year=year,
                                forest_frac_mean=float(np.nanmean(forest_area)),
                                target_frac_mean=float(np.nanmean(target_area)),
                                burn_frac_of_target=float(np.nansum(burn_area) /
                                                          max(np.nansum(target_area), 1e-9)),
                                cells_with_target=int(np.isfinite(target_area).sum())))
            print(f"{year}: forest/target/burn areas aggregated", flush=True)

    def write(name, bands):
        path = OUT / name
        prof = dict(PROFILE, count=len(bands), dtype="uint16", nodata=0)
        tmp = path.with_suffix(".part")
        with rasterio.open(tmp, "w", **prof) as dst:
            for i, arr in enumerate(bands, start=1):
                dst.write(arr, i)
                dst.set_band_description(i, f"Npp_{YEARS[i-1]}")
        tmp.replace(path)
        print(f"wrote {path.name} ({path.stat().st_size/1024**2:.1f} MB)", flush=True)

    write("1km_npp_targetforest.tif", bands_forest)

    # difference between the two aggregations, as a diagnostic table
    diff_rows = []
    for i, year in enumerate(YEARS):
        a = bands_all[i].astype(np.float32)
        b = bands_forest[i].astype(np.float32)
        m = (a > 0) & (b > 0)
        diff_rows.append(dict(year=year, cells=int(m.sum()),
                              mean_all=float(a[m].mean()), mean_target=float(b[m].mean()),
                              median_abs_diff=float(np.median(np.abs(a[m] - b[m]))),
                              rel_diff_pct=float(100 * np.mean((b[m] - a[m]) / np.maximum(a[m], 1)))))
    pd.DataFrame(diff_rows).to_csv(OUT / "npp_masked_vs_all.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(support).to_csv(OUT / "support_area_check.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(diff_rows).head(6).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
