"""Build the historical fire-event ledger from the raw MODIS stacks.

The ledger keeps one row per candidate record (early 24,003 workbook points and
late 12,052 archived points) with the verified fire year, the pre-fire forest
type, the repeat-fire check, the NPP availability flags and the cell-level
support statistics on the 1 km lattice.

Outputs under 02_events/
  candidates_all.csv        every candidate with status and reason
  event_registry.csv        unique (pixel, fire year) events with status
  event_pixel_links.csv     event -> 500 m pixel / 1 km cell / fire event id
  cell_support_1k.csv       per 1 km cell support statistics
  ledger_summary.json       counts through the inclusion cascade
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = gk.RUN
RAW = RUN.parent
GEE = RUN / "11_gee"
G1K = RUN / "03_grids" / "grid1k"
OUT = RUN / "02_events"
BOUNDARY = RAW.parent.parent / "history" / "data" / "data" / "GMS" / "MKarea.shp"

YEARS = list(range(2001, 2023))
EARLY_CANDIDATES = RAW / "20_rf3_native_review" / "cache" / "p2_early_candidate24003_xls.csv"
LATE_ROSTER = RAW / "02_sample_master" / "sample_registry_country.csv"

NPP_SCALE = 0.0001
THRESH = dict(forest=0.80, type_share=0.80, burn_share=0.75, npp_cov=0.90)
FIRE_EVENT_GRID_DEG = 0.05


def load_rosters() -> pd.DataFrame:
    early = pd.read_csv(EARLY_CANDIDATES)
    early = early.rename(columns={"POINT_X": "lon", "POINT_Y": "lat"})
    # the workbook carries three 8,001-row blocks; LC04 identifies the block type
    early["row_in_file"] = np.arange(len(early))
    early["block"] = early["row_in_file"] // 8001 + 1
    early["sample_id"] = [f"early_{i:05d}" for i in range(len(early))]
    early["cohort"] = "2003_2007"
    early["source_table"] = "point_0307(1).xls"
    early["source_row_id"] = early.get("Id", early["row_in_file"]).astype(str)
    early["author_type_code"] = early["block"].map({1: 5, 2: 2, 3: 4})
    early["author_fire_date"] = ""
    early = early[["cohort", "sample_id", "source_table", "source_row_id", "lon", "lat",
                   "author_type_code", "author_fire_date"]]

    late = pd.read_csv(LATE_ROSTER)
    late = late[late["cohort"] == "2013_2017"].copy()
    late = late.rename(columns={"longitude_wgs84": "lon", "latitude_wgs84": "lat",
                                "provided_fire_date": "author_fire_date"})
    late["source_table"] = "pointt1317 - copy(1).xlsx"
    late["source_row_id"] = late["sample_id"]
    late["author_type_code"] = np.nan
    late = late[["cohort", "sample_id", "source_table", "source_row_id", "lon", "lat",
                 "author_type_code", "author_fire_date"]]
    out = pd.concat([early, late], ignore_index=True)
    out["lon"] = pd.to_numeric(out["lon"], errors="coerce")
    out["lat"] = pd.to_numeric(out["lat"], errors="coerce")
    return out


def gms_mask() -> np.ndarray:
    """Boolean 500 m mask of the GMS boundary."""
    import geopandas as gpd
    from rasterio.features import rasterize
    g = gpd.read_file(BOUNDARY)
    shapes = [(geom, 1) for geom in g.geometry]
    mask = rasterize(shapes, out_shape=(gk.GRID500["height"], gk.GRID500["width"]),
                     transform=rasterio.transform.Affine(*gk.GRID500["transform"]),
                     fill=0, dtype="uint8")
    return mask.astype(bool)


def sample_stack(path: Path, rows: np.ndarray, cols: np.ndarray, count: int,
                 dtype=np.float64) -> np.ndarray:
    """Sample every band of a stack at the given pixel indices -> (count, npoints)."""
    out = np.full((count, len(rows)), np.nan, dtype=dtype)
    with rasterio.open(path) as ds:
        for b in range(1, min(count, ds.count) + 1):
            arr = ds.read(b)
            out[b - 1] = arr[rows, cols]
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    roster = load_rosters()
    print(f"candidates: {len(roster)} ({roster.cohort.value_counts().to_dict()})", flush=True)

    mask500 = gms_mask()
    r500, c500, inside500 = gk.lonlat_to_cell(gk.GRID500, roster.lon.values, roster.lat.values)
    in_gms = mask500[r500, c500] & inside500
    r1k, c1k, inside1k = gk.lonlat_to_cell(gk.GRID1K, roster.lon.values, roster.lat.values)
    roster["pix_row"], roster["pix_col"] = r500, c500
    roster["cell_row"], roster["cell_col"] = r1k, c1k
    roster["in_gms"] = in_gms & inside1k

    # ---- point-level raw values -------------------------------------------
    npp = sample_stack(GEE / "npp_500m.tif", r500, c500, len(YEARS)).T * NPP_SCALE
    qc = sample_stack(GEE / "nppqc_500m.tif", r500, c500, len(YEARS)).T
    lc = sample_stack(GEE / "lc_500m.tif", r500, c500, len(YEARS), dtype=np.int16).T
    burn = sample_stack(GEE / "burn_500m.tif", r500, c500, len(YEARS), dtype=np.int32).T
    burn[burn == gk.NODATA["burn"]] = 0

    yidx = {y: i for i, y in enumerate(YEARS)}

    # ---- fire year --------------------------------------------------------
    fire_year = np.full(len(roster), -1)
    evidence = np.array([""] * len(roster), dtype=object)
    late_year = pd.to_datetime(roster["author_fire_date"], errors="coerce", format="mixed").dt.year
    for i in range(len(roster)):
        if not roster.in_gms.iloc[i]:
            continue
        cohort = roster.cohort.iloc[i]
        if cohort == "2003_2007":
            burned = [y for y in range(2003, 2008) if burn[i, yidx[y]] > 0]
            if len(burned) == 1:
                fire_year[i] = burned[0]
                evidence[i] = f"MCD64A1 unique burn year {burned[0]}"
            elif len(burned) > 1:
                evidence[i] = "MCD64A1 multiple burn years " + ",".join(map(str, burned))
            else:
                evidence[i] = "MCD64A1 no burn 2003-2007"
        else:
            y = int(late_year.iloc[i]) if pd.notna(late_year.iloc[i]) else -1
            if y < 2000:
                evidence[i] = "author date unparsable"
                continue
            if burn[i, yidx[y]] > 0:
                fire_year[i] = y
                evidence[i] = f"author year {y} confirmed by MCD64A1 day {burn[i, yidx[y]]}"
            else:
                evidence[i] = f"author year {y} not confirmed by MCD64A1"
    roster["fire_year"] = fire_year
    roster["year_evidence"] = evidence

    # ---- pre-fire forest type --------------------------------------------
    type_prev = np.full(len(roster), -1, dtype=np.int16)
    for i in range(len(roster)):
        y = fire_year[i]
        if y > 0 and (y - 1) in yidx:
            type_prev[i] = int(lc[i, yidx[y - 1]])
    roster["type_prev"] = type_prev

    # ---- NPP window -------------------------------------------------------
    npp_pre = np.full(len(roster), np.nan)
    npp_post = np.full((len(roster), 5), np.nan)
    repeat_burn = np.zeros(len(roster), dtype=bool)
    for i in range(len(roster)):
        y = fire_year[i]
        if y <= 0:
            continue
        if (y - 1) in yidx:
            npp_pre[i] = npp[i, yidx[y - 1]]
        for k in range(1, 6):
            if (y + k) in yidx:
                npp_post[i, k - 1] = npp[i, yidx[y + k]]
                if burn[i, yidx[y + k]] > 0:
                    repeat_burn[i] = True
    roster["npp_pre"] = npp_pre
    for k in range(5):
        roster[f"npp_y{k+1}"] = npp_post[:, k]
    roster["repeat_burn"] = repeat_burn
    roster["npp_window_ok"] = (np.isfinite(npp_pre) & (npp_pre > 0) &
                               np.isfinite(npp_post).all(axis=1) & (npp_post > 0).all(axis=1))
    roster["npp_qc_pre"] = [qc[i, yidx[fire_year[i] - 1]] if fire_year[i] > 0 else np.nan
                            for i in range(len(roster))]

    # ---- cell support statistics -----------------------------------------
    forest = sample_stack(G1K / "1km_forest_frac.tif", r1k, c1k, len(YEARS)).T
    f2 = sample_stack(G1K / "1km_f2.tif", r1k, c1k, len(YEARS)).T
    f4 = sample_stack(G1K / "1km_f4.tif", r1k, c1k, len(YEARS)).T
    f5 = sample_stack(G1K / "1km_f5.tif", r1k, c1k, len(YEARS)).T
    bfrac = sample_stack(G1K / "1km_burn_frac.tif", r1k, c1k, len(YEARS)).T
    covf = sample_stack(G1K / "1km_nppcov_forest.tif", r1k, c1k, len(YEARS)).T

    cell_forest = np.full(len(roster), np.nan)
    cell_type = np.full(len(roster), np.nan)
    cell_burn = np.full(len(roster), np.nan)
    cell_cov = np.full(len(roster), np.nan)
    for i in range(len(roster)):
        y = fire_year[i]
        if y <= 0:
            continue
        j = yidx[y - 1]
        cell_forest[i] = forest[i, j] / 100.0
        t = type_prev[i]
        frac = {2: f2, 4: f4, 5: f5}.get(int(t))
        cell_type[i] = frac[i, j] / 100.0 if frac is not None else np.nan
        cell_burn[i] = bfrac[i, yidx[y]] / 100.0
        ks = [yidx[y - 1]] + [yidx[y + k] for k in range(1, 6) if (y + k) in yidx]
        cell_cov[i] = min(covf[i, k] for k in ks) / 100.0 if ks else np.nan
    roster["cell_forest_frac"] = cell_forest
    roster["cell_type_frac"] = cell_type
    roster["cell_burn_frac"] = cell_burn
    roster["cell_npp_cov"] = cell_cov

    # ---- status -----------------------------------------------------------
    def classify(row) -> tuple[str, str]:
        if not row.in_gms:
            return "outside_gms", "point outside the GMS boundary or the analysis grid"
        if row.fire_year <= 0:
            if "active" in str(row.year_evidence) or "not confirmed" in str(row.year_evidence):
                return "late_unconfirmed", row.year_evidence
            return "unresolved_year", row.year_evidence
        if not np.isfinite(row.type_prev) or int(row.type_prev) not in (2, 4, 5):
            return "not_target_type", f"LC(Y-1)={row.type_prev} not in EBF/DBF/MF"
        if row.repeat_burn:
            return "repeat_fire", "a second fire was detected in Y+1..Y+5"
        if not row.npp_window_ok:
            return "npp_window_incomplete", "Y-1 or one of Y+1..Y+5 lacks a positive NPP"
        if not (row.cell_forest_frac >= THRESH["forest"]):
            return "below_forest", f"forest share {row.cell_forest_frac:.2f} < 0.80"
        if not (row.cell_type_frac >= THRESH["type_share"]):
            return "below_type", f"type share {row.cell_type_frac:.2f} < 0.80"
        if not (row.cell_burn_frac >= THRESH["burn_share"]):
            return "below_burn", f"burn share {row.cell_burn_frac:.2f} < 0.75"
        if not (row.cell_npp_cov >= THRESH["npp_cov"]):
            return "below_npp_cov", f"NPP coverage {row.cell_npp_cov:.2f} < 0.90"
        return "main", "all inclusion criteria met"

    status, reason = zip(*[classify(r) for r in roster.itertuples()])
    roster["status"] = status
    roster["status_reason"] = reason
    roster["author_type_match"] = np.where(
        roster.author_type_code.notna(),
        roster.author_type_code.astype("Int64") == roster.type_prev.astype("Int64"), pd.NA)

    # ---- dedupe to unique (pixel, fire year) events -----------------------
    main = roster[roster.status == "main"].copy()
    main["fire_event_id"] = [
        f"{int(y)}_{math.floor(lon / FIRE_EVENT_GRID_DEG)}_{math.floor(lat / FIRE_EVENT_GRID_DEG)}"
        for y, lon, lat in zip(main.fire_year, main.lon, main.lat)]
    main["event_id"] = main["cohort"] + "_" + main["pix_row"].astype(str) + "_" + \
        main["pix_col"].astype(str) + "_" + main["fire_year"].astype(str)
    grouped = (main.groupby("event_id")
               .agg(cohort=("cohort", "first"), fire_year=("fire_year", "first"),
                    fire_event_id=("fire_event_id", "first"),
                    pix_row=("pix_row", "first"), pix_col=("pix_col", "first"),
                    cell_row=("cell_row", "first"), cell_col=("cell_col", "first"),
                    lon=("lon", "first"), lat=("lat", "first"),
                    forest_type_pre=("type_prev", "first"),
                    n_records=("sample_id", "size"),
                    sample_ids=("sample_id", lambda s: ";".join(s)),
                    npp_pre=("npp_pre", "first"),
                    npp_y1=("npp_y1", "first"), npp_y2=("npp_y2", "first"),
                    npp_y3=("npp_y3", "first"), npp_y4=("npp_y4", "first"),
                    npp_y5=("npp_y5", "first"),
                    cell_forest_frac=("cell_forest_frac", "first"),
                    cell_type_frac=("cell_type_frac", "first"),
                    cell_burn_frac=("cell_burn_frac", "first"),
                    cell_npp_cov=("cell_npp_cov", "first"),
                    author_type_match=("author_type_match", "first"))
               .reset_index())
    grouped["site_id"] = grouped["cohort"] + "_" + grouped["pix_row"].astype(str) + "_" + \
        grouped["pix_col"].astype(str)

    roster.to_csv(OUT / "candidates_all.csv", index=False, encoding="utf-8-sig")
    grouped.to_csv(OUT / "event_registry.csv", index=False, encoding="utf-8-sig")
    grouped[["event_id", "fire_event_id", "cohort", "fire_year", "pix_row", "pix_col",
             "cell_row", "cell_col", "lon", "lat", "forest_type_pre", "site_id"]].to_csv(
        OUT / "event_pixel_links.csv", index=False, encoding="utf-8-sig")

    summary = {
        "candidates": int(len(roster)),
        "by_cohort": roster.cohort.value_counts().to_dict(),
        "status_counts": roster.status.value_counts().to_dict(),
        "status_by_cohort": roster.groupby(["cohort", "status"]).size()
                                   .unstack(fill_value=0).to_dict(orient="index"),
        "type_counts_main": grouped.forest_type_pre.value_counts().to_dict(),
        "author_type_mismatch": int((roster.author_type_match == False).sum()),
        "independent_events": int(len(grouped)),
        "independent_fire_events": int(grouped.fire_event_id.nunique()),
        "cells": int(grouped[["cell_row", "cell_col"]].drop_duplicates().shape[0]),
        "thresholds": THRESH,
        "npp_scale": NPP_SCALE,
    }
    (OUT / "ledger_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
