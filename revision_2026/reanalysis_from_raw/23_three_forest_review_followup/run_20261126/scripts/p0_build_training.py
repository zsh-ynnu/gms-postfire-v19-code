"""P0.2b — rebuild the two training tables on the corrected support.

Changes against RUN22:
  * folds and controls come from the leakage-free v2 assignment
  * the 1 km NPP is the forest-masked aggregation (target IGBP 2/4/5 in that year)
  * coverage uses the forest-masked coverage raster
  * the 500 m row of a burned event uses the event's own MOD17 pixel; a control
    uses the pixel that contains its 1 km cell centre (documented limitation)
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

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
RUN22 = RAW / "22_three_forest_rri_redesign"
GEE = RUN22 / "11_gee"
G1K = RUN22 / "03_grids" / "grid1k"
SUP = RUN / "02_p0_support"
FOLDS = RUN / "01_p0_folds"
CLIM = RUN22 / "01_climate" / "stacks"
OUT = RUN / "02_p0_support"
YEARS = list(range(2001, 2023))
BIOS = ["bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9", "bio10",
        "bio11", "bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18", "bio19"]
STATIC = ["elev", "slope", "tri", "aspect", "dtb", "ph", "cfvo", "sand", "silt", "tn", "clay", "soc"]
NPP_SCALE = 0.0001
OFFSETS = [-1, 1, 2, 3, 4, 5]


def main() -> int:
    events = pd.read_csv(FOLDS / "fold_assignment_v2.csv")
    reg = pd.read_csv(RUN22 / "02_events" / "event_registry.csv")
    events = events.merge(reg[["event_id", "cell_npp_cov"]], on="event_id", how="left")
    ctrl = pd.read_csv(FOLDS / "control_matches_v2.csv")
    print(f"events {len(events)}, controls {len(ctrl)}", flush=True)

    # ---- site table ------------------------------------------------------
    burned = events[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row",
                     "cell_col", "pix_row", "pix_col", "fold_id_v2", "cell_npp_cov"]].copy()
    burned["fire_status"] = 1
    burned["site_id"] = burned.event_id
    burned["pair_id"] = burned.event_id
    burned["weight"] = 1.0
    burned = burned.rename(columns={"fold_id_v2": "fold_id"})

    controls = ctrl[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row",
                     "cell_col", "weight", "fold_id_v2"]].copy()
    controls["fire_status"] = 0
    controls["pair_id"] = controls.event_id
    controls["site_id"] = (controls.cohort.astype(str) + "_c_" + controls.cell_row.astype(str)
                           + "_" + controls.cell_col.astype(str) + "_" + controls.index.astype(str))
    controls = controls.rename(columns={"fold_id_v2": "fold_id"})
    controls["cell_npp_cov"] = np.nan
    controls["pix_row"] = np.nan
    controls["pix_col"] = np.nan
    sites = pd.concat([burned, controls], ignore_index=True)

    # control native pixel = pixel containing the 1 km cell centre
    a5, _, c5, _, e5, f5 = gk.GRID500["transform"]
    lon1, lat1 = gk.cell_centres(gk.GRID1K)
    need = sites.pix_row.isna()
    sites.loc[need, "pix_row"] = np.floor((lat1[sites.loc[need, "cell_row"].to_numpy()] - f5) / e5).astype(int)
    sites.loc[need, "pix_col"] = np.floor((lon1[sites.loc[need, "cell_col"].to_numpy()] - c5) / a5).astype(int)
    sites["pix_row"] = sites.pix_row.clip(0, gk.GRID500["height"] - 1).astype(int)
    sites["pix_col"] = sites.pix_col.clip(0, gk.GRID500["width"] - 1).astype(int)

    # ---- predictors ------------------------------------------------------
    with rasterio.open(G1K / "1km_static.tif") as ds:
        names = [ds.descriptions[i] for i in range(ds.count)]
        stat = {n: ds.read(names.index(n) + 1)[sites.cell_row.to_numpy(), sites.cell_col.to_numpy()]
                for n in STATIC}
    with rasterio.open(CLIM / "baseline_18.tif") as ds:
        clim = {b: ds.read(i + 1)[sites.cell_row.to_numpy(), sites.cell_col.to_numpy()]
                for i, b in enumerate(BIOS)}
    for k, v in {**clim, **stat}.items():
        sites[k] = v

    # ---- observed NPP rows ----------------------------------------------
    npp1k = {}
    cov1k = {}
    with rasterio.open(SUP / "1km_npp_targetforest.tif") as ds:
        for i, y in enumerate(YEARS, start=1):
            npp1k[y] = ds.read(i)
    with rasterio.open(G1K / "1km_nppcov_forest.tif") as ds:
        for i, y in enumerate(YEARS, start=1):
            cov1k[y] = ds.read(i)
    npp5 = {}
    with rasterio.open(GEE / "npp_500m.tif") as ds:
        for i, y in enumerate(YEARS, start=1):
            npp5[y] = ds.read(i)

    def long_table(npp_reader, cov_reader, grid_prefix):
        rows = []
        for rec in sites.itertuples():
            y = int(rec.fire_year)
            for off in OFFSETS:
                yr = y + off
                if yr not in npp1k:
                    continue
                rows.append(dict(
                    site_id=rec.site_id, pair_id=rec.pair_id, event_id=rec.event_id,
                    fire_status=int(rec.fire_status), forest_type_pre=int(rec.forest_type_pre),
                    Y=y, fire_year=y, year=yr, offset=off,
                    observed_npp=npp_reader(rec, yr),
                    coverage_fraction=cov_reader(rec, yr),
                    sample_weight=float(rec.weight), fold_id=float(rec.fold_id),
                    cohort=rec.cohort, cell_row=int(rec.cell_row), cell_col=int(rec.cell_col)))
        df = pd.DataFrame(rows)
        df["grid_id"] = grid_prefix + df.site_id.astype(str) + "_" + df.year.astype(str)
        df = df.merge(sites[["site_id"] + BIOS + STATIC], on="site_id", how="left")
        n_year = df[df.offset != -1].groupby("site_id").size().rename("n_year")
        df = df.merge(n_year, on="site_id", how="left")
        df["n_year"] = df.n_year.fillna(1)
        df["sample_weight"] = np.where(df.offset == -1, df.sample_weight,
                                       df.sample_weight / df.n_year)
        return df.drop(columns=["n_year"])

    def reader1k(rec, yr):
        return float(npp1k[yr][rec.cell_row, rec.cell_col]) * NPP_SCALE

    def cover1k(rec, yr):
        return float(cov1k[yr][rec.cell_row, rec.cell_col]) / 100.0

    def reader500(rec, yr):
        return float(npp5[yr][rec.pix_row, rec.pix_col]) * NPP_SCALE

    long1k = long_table(reader1k, cover1k, "1k_")
    long500 = long_table(reader500, lambda rec, yr: 1.0, "500_")
    order = ["grid_id", "site_id", "pair_id", "event_id", "Y", "fire_year", "year", "offset",
             "fire_status", "forest_type_pre", "observed_npp", "sample_weight",
             "coverage_fraction", "fold_id", "cohort", "cell_row", "cell_col"] + BIOS + STATIC
    long1k[order].to_parquet(OUT / "train_1km_v2.parquet", index=False)
    long500[order].to_parquet(OUT / "train_500m_v2.parquet", index=False)

    summary = dict(sites=int(len(sites)), events=int((sites.fire_status == 1).sum()),
                   controls=int((sites.fire_status == 0).sum()),
                   rows_1km=int(len(long1k)), rows_500m=int(len(long500)),
                   pre_rows_by_type=(long1k[long1k.offset == -1]
                                     .groupby("forest_type_pre").size().to_dict()),
                   fold_events=events[events.event_id.isin(ctrl.event_id)]
                                .fold_id_v2.value_counts().sort_index().to_dict(),
                   npp_source="1km_npp_targetforest.tif (target IGBP 2/4/5)",
                   npp500_source="event own pixel (burned) / cell-centre pixel (controls)")
    (OUT / "training_v2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
