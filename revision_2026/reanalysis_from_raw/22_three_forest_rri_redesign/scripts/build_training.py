"""Assemble the two long training tables (1 km and 500 m) with matched controls.

Row keys: grid_id, fire_event_id, pair_id, Y, year, offset, fire_status,
forest_type_pre, observed_npp, sample_weight, coverage_fraction, fold_id plus the
ordered feature columns.  Climate is the multiannual baseline window; label
years are Y-1 (pre-fire) and Y+1..Y+5.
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
GEE = RUN / "11_gee"
CLIM = RUN / "01_climate" / "stacks"
OUT = RUN / "04_train"
EV = RUN / "02_events"
YEARS = list(range(2001, 2023))
BIOS = ["bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9", "bio10",
        "bio11", "bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18", "bio19"]
STATIC = ["elev", "slope", "tri", "aspect", "dtb", "ph", "cfvo", "sand", "silt", "tn", "clay", "soc"]
NPP_SCALE = 0.0001
OFFSETS = [-1, 1, 2, 3, 4, 5]


def read_cells(path: Path, band: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(band)[rows, cols]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EV / "event_registry.csv")
    matches = pd.read_csv(EV / "control_matches.csv")
    folds = pd.read_csv(EV / "fold_assignment.csv")
    events = events.merge(folds[["event_id", "fold_id"]], on="event_id", how="left")
    print(f"events {len(events)}, matches {len(matches)}", flush=True)

    # ---------------- site table (burned + controls) ----------------------
    burned = events[["event_id", "cohort", "fire_year", "fire_event_id", "cell_row", "cell_col",
                     "lon", "lat", "forest_type_pre", "fold_id", "cell_npp_cov"]].copy()
    burned["fire_status"] = 1
    burned["pair_id"] = burned["event_id"]
    burned["site_id"] = burned["event_id"]
    burned["sample_weight"] = 1.0

    ctrl = matches[["event_id", "cell_row", "cell_col", "weight", "fire_year", "cohort",
                    "forest_type_pre"]].copy()
    ctrl["fire_status"] = 0
    ctrl["pair_id"] = ctrl["event_id"]
    ctrl["site_id"] = (ctrl["cohort"] + "_" + ctrl["cell_row"].astype(str) + "_" +
                       ctrl["cell_col"].astype(str) + "_ctrl_" + ctrl.index.astype(str))
    ctrl = ctrl.rename(columns={"weight": "sample_weight"})
    ctrl["cell_npp_cov"] = np.nan
    ctrl = ctrl.merge(folds[["event_id", "fold_id"]], on="event_id", how="left")
    ctrl["lon"] = np.nan
    ctrl["lat"] = np.nan
    ctrl["fire_event_id"] = events.set_index("event_id").fire_event_id.reindex(ctrl.event_id).values

    sites = pd.concat([burned, ctrl], ignore_index=True)
    sites = sites.drop_duplicates(subset=["site_id"])
    print(f"sites {len(sites)} ({sites.fire_status.value_counts().to_dict()})", flush=True)

    # ---------------- climate and static features (1 km) ------------------
    with rasterio.open(CLIM / "baseline_18.tif") as ds:
        clim_rows = []
        for i, name in enumerate(BIOS, start=1):
            clim_rows.append(read_cells(CLIM / "baseline_18.tif", i, sites.cell_row.values,
                                        sites.cell_col.values))
    clim = np.vstack(clim_rows).T
    with rasterio.open(G1K / "1km_static.tif") as ds:
        names = [ds.descriptions[i] for i in range(ds.count)]
        stat_rows = [ds.read(names.index(n) + 1)[sites.cell_row.values, sites.cell_col.values]
                     for n in STATIC]
    stat = np.vstack(stat_rows).T

    for i, name in enumerate(BIOS):
        sites[name] = clim[:, i]
    for i, name in enumerate(STATIC):
        sites[name] = stat[:, i]

    # ---------------- observed NPP rows -----------------------------------
    def build_long(sites: pd.DataFrame, npp_reader, coverage_reader=None) -> pd.DataFrame:
        out = []
        for rec in sites.itertuples():
            y = int(rec.fire_year)
            for off in OFFSETS:
                yr = y + off
                if yr not in YEARS:
                    continue
                val = npp_reader(rec, yr)
                cov = coverage_reader(rec, yr) if coverage_reader else 1.0
                out.append(dict(site_id=rec.site_id, pair_id=rec.pair_id,
                                fire_event_id=rec.fire_event_id, Y=y, year=yr, offset=off,
                                fire_status=int(rec.fire_status),
                                forest_type_pre=int(rec.forest_type_pre),
                                observed_npp=val, sample_weight=float(rec.sample_weight),
                                coverage_fraction=cov, fold_id=float(rec.fold_id),
                                cohort=rec.cohort))
        return pd.DataFrame(out)

    # 1 km reader: NPP averaged over the 1 km cell
    npp_cache = {}
    with rasterio.open(G1K / "1km_npp.tif") as ds:
        for yr in YEARS:
            npp_cache[yr] = ds.read(YEARS.index(yr) + 1)
    cov_cache = {}
    with rasterio.open(G1K / "1km_nppcov_forest.tif") as ds:
        for yr in YEARS:
            cov_cache[yr] = ds.read(YEARS.index(yr) + 1)

    def reader1k(rec, yr):
        return float(npp_cache[yr][rec.cell_row, rec.cell_col]) * NPP_SCALE

    def coverage1k(rec, yr):
        return float(cov_cache[yr][rec.cell_row, rec.cell_col]) / 100.0

    long1k = build_long(sites, reader1k, coverage1k)
    long1k["grid_id"] = ("1k_" + long1k.site_id.astype(str))
    long1k = long1k.merge(sites[["site_id"] + BIOS + STATIC], on="site_id", how="left")

    # 500 m reader: the native pixel that contains the event / control cell centre
    a5 = gk.GRID500["transform"][0]
    c5 = gk.GRID500["transform"][2]
    f5 = gk.GRID500["transform"][5]
    e5 = gk.GRID500["transform"][4]
    lon1, lat1 = gk.cell_centres(gk.GRID1K)
    pix_row = np.floor((lat1[sites.cell_row.values] - f5) / e5).astype(int)
    pix_col = np.floor((lon1[sites.cell_col.values] - c5) / a5).astype(int)
    pix_row = np.clip(pix_row, 0, gk.GRID500["height"] - 1)
    pix_col = np.clip(pix_col, 0, gk.GRID500["width"] - 1)
    sites["pix_row"], sites["pix_col"] = pix_row, pix_col

    npp500 = {}
    with rasterio.open(GEE / "npp_500m.tif") as ds:
        for yr in YEARS:
            arr = ds.read(YEARS.index(yr) + 1)
            npp500[yr] = arr[pix_row, pix_col].astype(np.float64) * NPP_SCALE

    def reader500(rec, yr):
        return float(npp500[yr][rec.Index])

    long500 = build_long(sites.reset_index(drop=True), reader500)
    long500["grid_id"] = ("500_" + long500.site_id.astype(str) + "_" + long500.year.astype(str))
    long500 = long500.merge(sites[["site_id"] + BIOS + STATIC], on="site_id", how="left")

    # ---------------- weights ---------------------------------------------
    def set_weights(df: pd.DataFrame) -> pd.DataFrame:
        # each event contributes one unit of weight spread over its years and controls
        n_year = df[df.offset != -1].groupby("site_id").size().rename("n_year")
        df = df.merge(n_year, on="site_id", how="left")
        df["n_year"] = df["n_year"].fillna(1)
        df["sample_weight"] = np.where(df.offset == -1,
                                       df["sample_weight"],
                                       df["sample_weight"] / df["n_year"])
        return df.drop(columns=["n_year"])

    long1k = set_weights(long1k)
    long500 = set_weights(long500)

    order = ["grid_id", "site_id", "pair_id", "fire_event_id", "Y", "year", "offset",
             "fire_status", "forest_type_pre", "observed_npp", "sample_weight",
             "coverage_fraction", "fold_id", "cohort"] + BIOS + STATIC
    long1k = long1k[order]
    long500 = long500[order]
    try:
        long1k.to_parquet(OUT / "train_chelsa1km.parquet", index=False)
        long500.to_parquet(OUT / "train_native500.parquet", index=False)
    except Exception as exc:  # noqa: BLE001 - parquet is optional
        print(f"parquet unavailable ({exc}); falling back to CSV", flush=True)
        long1k.to_csv(OUT / "train_chelsa1km.csv", index=False, encoding="utf-8-sig")
        long500.to_csv(OUT / "train_native500.csv", index=False, encoding="utf-8-sig")
    long1k.head(2000).to_csv(OUT / "train_chelsa1km_head.csv", index=False, encoding="utf-8-sig")

    meta = dict(rows_1km=int(len(long1k)), rows_500m=int(len(long500)),
                sites=int(len(sites)), climates=BIOS, static=STATIC,
                offsets=OFFSETS, npp_scale=NPP_SCALE,
                coverage_by_type=(long1k[long1k.offset == -1]
                                  .groupby("forest_type_pre").size().to_dict()))
    (OUT / "training_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
