"""Point-level fallback path built from the archived MODIS point extracts.

The regional raster export needs Earth Engine, which is intermittently blocked
from this host.  This module builds a complete, runnable analysis on the point
extracts that already exist locally (native 500 m pixel per sample), so the
modelling chain can be exercised and a partial result delivered while the
regional export waits.  It uses the same estimators, weights, folds and climate
stacks as the grid path.

Stages
  ledger   fire year, type, NPP window and repeat-fire checks per sample
  match    up to five eligible controls per event from the evaluated candidate pool
  train    long training table with baseline climate at the 1 km cell
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = gk.RUN
RAW = RUN.parent
G1K = RUN / "03_grids" / "grid1k"
CLIM = RUN / "01_climate" / "stacks"
EV = RUN / "02_events"
TRAIN = RUN / "04_train"
EXTRACTS = RAW / "04_raw_point_extracts"
PROCESSED = RAW / "05_processed"
REGISTRY = RAW / "02_sample_master" / "sample_registry_country.csv"

BIOS = ["bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9", "bio10",
        "bio11", "bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18", "bio19"]
STATIC = ["elev", "slope"]
YEARS = list(range(2001, 2023))
NPP_SCALE = 0.0001
OFFSETS = [-1, 1, 2, 3, 4, 5]


def read_concat(pattern: str) -> pd.DataFrame:
    files = sorted(EXTRACTS.glob(pattern))
    frames = [pd.read_csv(f) for f in files]
    return pd.concat(frames, ignore_index=True)


def load_points() -> pd.DataFrame:
    reg = pd.read_csv(REGISTRY)
    reg["y_author"] = pd.to_datetime(reg.get("provided_fire_date"), errors="coerce",
                                     format="mixed").dt.year

    mod17 = read_concat("mod17_*.csv")
    mod17 = mod17.drop_duplicates("sample_id")
    lc = read_concat("mcd12_*.csv").drop_duplicates("sample_id")
    burn = read_concat("mcd64a1_*.csv").drop_duplicates("sample_id")
    terr = read_concat("event_terrain.csv").drop_duplicates("sample_id")

    mod17 = mod17.set_index("sample_id")
    lc = lc.set_index("sample_id")
    burn = burn.set_index("sample_id")
    terr = terr.set_index("sample_id")

    out = reg[["cohort", "sample_id", "longitude_wgs84", "latitude_wgs84", "iso3"]].copy()
    out = out.rename(columns={"longitude_wgs84": "lon", "latitude_wgs84": "lat"})
    out = out.set_index("sample_id")
    out["y_author"] = reg.set_index("sample_id").y_author

    npp = np.full((len(out), len(YEARS)), np.nan)
    lcs = np.full((len(out), len(YEARS)), np.nan)
    burned = np.full((len(out), len(YEARS)), np.nan)
    for i, y in enumerate(YEARS):
        if f"Npp_{y}" in mod17.columns:
            npp[:, i] = mod17[f"Npp_{y}"].reindex(out.index).to_numpy() * NPP_SCALE
        if f"LC_{y}" in lc.columns:
            lcs[:, i] = lc[f"LC_{y}"].reindex(out.index).to_numpy()
        month_cols = [f"BurnDate_{y}_{m:02d}" for m in range(1, 13)]
        present = [c for c in month_cols if c in burn.columns]
        if present:
            burned[:, i] = burn[present].reindex(out.index).max(axis=1).to_numpy()
    out["elevation"] = terr["elevation"].reindex(out.index)
    out["slope"] = terr["slope"].reindex(out.index)

    yidx = {y: i for i, y in enumerate(YEARS)}
    fire_year = np.full(len(out), -1)
    evidence = np.array([""] * len(out), dtype=object)
    for i, (sid, row) in enumerate(out.iterrows()):
        if row.cohort == "2003_2007":
            years = [y for y in range(2003, 2008) if np.nan_to_num(burned[i, yidx[y]]) > 0]
            if len(years) == 1:
                fire_year[i] = years[0]
                evidence[i] = f"MCD64A1 unique burn year {years[0]}"
            elif len(years) > 1:
                evidence[i] = "multiple burn years " + ",".join(map(str, years))
            else:
                evidence[i] = "no burn 2003-2007"
        else:
            y = row.y_author
            if pd.notna(y) and 2001 <= int(y) <= 2022:
                y = int(y)
                if np.nan_to_num(burned[i, yidx[y]]) > 0:
                    fire_year[i] = y
                    evidence[i] = f"author year {y} confirmed by MCD64A1"
                else:
                    evidence[i] = f"author year {y} not confirmed"
            else:
                evidence[i] = "author year unparsable"
    out["fire_year"] = fire_year
    out["year_evidence"] = evidence

    out["type_prev"] = [lcs[i, yidx[y - 1]] if y > 0 and (y - 1) in yidx else np.nan
                        for i, y in enumerate(fire_year)]
    out["npp_pre"] = [npp[i, yidx[y - 1]] if y > 0 else np.nan for i, y in enumerate(fire_year)]
    for k in range(1, 6):
        out[f"npp_y{k}"] = [npp[i, yidx[y + k]] if y > 0 and (y + k) in yidx else np.nan
                            for i, y in enumerate(fire_year)]
    out["repeat_burn"] = [any(np.nan_to_num(burned[i, yidx[y + k]]) > 0
                              for k in range(1, 6) if y > 0 and (y + k) in yidx)
                          for i, y in enumerate(fire_year)]
    post = out[[f"npp_y{k}" for k in range(1, 6)]].to_numpy()
    out["npp_window_ok"] = np.isfinite(out.npp_pre) & (out.npp_pre > 0) & \
        np.isfinite(post).all(axis=1) & (post > 0).all(axis=1)

    def status(row) -> tuple[str, str]:
        if row.fire_year <= 0:
            return "unresolved_year", row.year_evidence
        if int(row.type_prev) not in (2, 4, 5):
            return "not_target_type", f"LC(Y-1)={int(row.type_prev)}"
        if row.repeat_burn:
            return "repeat_fire", "second fire detected in Y+1..Y+5"
        if not row.npp_window_ok:
            return "npp_window_incomplete", "Y-1 or a post-fire year lacks positive NPP"
        return "main", "ok"

    st = [status(r) for r in out.itertuples()]
    out["status"] = [s[0] for s in st]
    out["status_reason"] = [s[1] for s in st]
    return out.reset_index()


def stage_ledger() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    pts = load_points()
    pts.to_csv(EV / "point_ledger.csv", index=False, encoding="utf-8-sig")
    summary = dict(samples=int(len(pts)), status=pts.status.value_counts().to_dict(),
                   by_type=pts[pts.status == "main"].type_prev.value_counts().to_dict(),
                   by_cohort=pts[pts.status == "main"].cohort.value_counts().to_dict())
    (EV / "point_ledger_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def stage_match() -> int:
    pts = pd.read_csv(EV / "point_ledger.csv")
    main = pts[pts.status == "main"].copy()
    main["fire_event_id"] = [f"{int(y)}_{int(np.floor(lon / 0.05))}_{int(np.floor(lat / 0.05))}"
                             for y, lon, lat in zip(main.fire_year, main.lon, main.lat)]
    cand = pd.read_csv(PROCESSED / "control_candidates_evaluated.csv")
    cand = cand[(cand.eligible) & (cand.event_id.isin(set(main.sample_id)))]
    print(f"eligible control rows for main events: {len(cand)}", flush=True)

    # rng-free ranking: distance then candidate id, at most five per event
    cand = cand.sort_values(["event_id", "dist_km", "cand_id"])
    chosen = cand.groupby("event_id").head(5).copy()
    chosen["weight"] = 1.0 / chosen.groupby("event_id").event_id.transform("size")

    # attach control NPP / land cover / burn from the per-fire-year control extracts
    needed = set(chosen.cand_id)
    frames = []
    for f in sorted(EXTRACTS.glob("ctrl_*.csv")):
        d = pd.read_csv(f)
        d = d[d.cand_id.isin(needed)]
        if len(d):
            frames.append(d)
    ctrl = pd.concat(frames, ignore_index=True).drop_duplicates("cand_id")
    keep = ["cand_id"] + [f"Npp_{y}" for y in range(2002, 2023)]
    keep = [c for c in keep if c in ctrl.columns]
    ctrl = ctrl[keep]
    chosen = chosen.merge(ctrl, on="cand_id", how="left")
    chosen.to_csv(EV / "point_controls.csv", index=False, encoding="utf-8-sig")
    print(f"events matched: {chosen.event_id.nunique()}, control rows {len(chosen)}", flush=True)
    return 0


def stage_train() -> int:
    TRAIN.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(EV / "point_ledger.csv")
    main = pts[pts.status == "main"].copy()
    main["fire_event_id"] = [f"{int(y)}_{int(np.floor(lon / 0.05))}_{int(np.floor(lat / 0.05))}"
                             for y, lon, lat in zip(main.fire_year, main.lon, main.lat)]
    main = main.rename(columns={"sample_id": "site_id", "type_prev": "forest_type_pre"})
    main["event_id"] = main.site_id
    main["fire_status"] = 1
    main["pair_id"] = main.site_id
    main["sample_weight"] = 1.0
    main["row"] = np.nan
    main["col"] = np.nan

    con = pd.read_csv(EV / "point_controls.csv")
    con = con.merge(main[["site_id", "fire_year", "forest_type_pre", "cohort"]],
                    left_on="event_id", right_on="site_id", how="inner", suffixes=("", "_ev"))
    long_rows = []
    for rec in con.itertuples():
        for off in OFFSETS:
            yr = int(rec.fire_year) + off
            col = f"Npp_{yr}"
            long_rows.append(dict(site_id=rec.cand_id, pair_id=rec.event_id,
                                  event_id=rec.event_id, fire_status=0,
                                  forest_type_pre=int(rec.forest_type_pre),
                                  fire_year=int(rec.fire_year), year=yr, offset=off,
                                  observed_npp=float(getattr(rec, col, np.nan)) * NPP_SCALE
                                  if hasattr(rec, col) else np.nan,
                                  sample_weight=float(rec.weight),
                                  elev=float(rec.elevation), slope=float(rec.slope),
                                  cohort=rec.cohort))
    con_long = pd.DataFrame(long_rows)

    burn_rows = []
    for rec in main.itertuples():
        for off in OFFSETS:
            col = f"npp_y{off}" if off > 0 else "npp_pre"
            burn_rows.append(dict(site_id=rec.site_id, pair_id=rec.site_id, event_id=rec.site_id,
                                  fire_status=1, forest_type_pre=int(rec.forest_type_pre),
                                  fire_year=int(rec.fire_year), year=int(rec.fire_year) + off,
                                  offset=off, observed_npp=float(getattr(rec, col)),
                                  sample_weight=1.0, elev=float(rec.elevation),
                                  slope=float(rec.slope), cohort=rec.cohort))
    burn_long = pd.DataFrame(burn_rows)
    long = pd.concat([burn_long, con_long], ignore_index=True)

    # folds: 1 degree blocks over the events, inherited by their controls
    rng = np.random.default_rng(20261126)
    events = main[["site_id", "lon", "lat", "forest_type_pre"]].copy()
    events["block_lon"] = np.floor(events.lon / 1.0).astype(int)
    events["block_lat"] = np.floor(events.lat / 1.0).astype(int)
    blocks = events[["block_lon", "block_lat", "forest_type_pre"]].drop_duplicates()
    fold_of = {}
    for t, g in blocks.groupby("forest_type_pre"):
        g = g.sample(frac=1.0, random_state=20261126).reset_index(drop=True)
        for i, row in g.iterrows():
            fold_of[(row.block_lon, row.block_lat)] = i % 5 + 1
    events["fold_id"] = [fold_of[(a, b)] for a, b in zip(events.block_lon, events.block_lat)]
    long = long.merge(events[["site_id", "fold_id"]], on="site_id", how="left")
    # controls inherit the fold of their paired event
    fold_ev = dict(zip(events.site_id, events.fold_id))
    long["fold_id"] = long.apply(
        lambda r: fold_ev.get(r.site_id, fold_ev.get(r.pair_id, np.nan)), axis=1)

    # climate at the containing 1 km cell
    lon_all = long.site_id.map(pts.set_index("sample_id").lon)
    lat_all = long.site_id.map(pts.set_index("sample_id").lat)
    missing = lon_all.isna()
    if missing.any():
        ev_lon = main.set_index("site_id").lon
        ev_lat = main.set_index("site_id").lat
        lon_all = lon_all.fillna(long.pair_id.map(ev_lon))
        lat_all = lat_all.fillna(long.pair_id.map(ev_lat))
    r1k, c1k, inside = gk.lonlat_to_cell(gk.GRID1K, lon_all.to_numpy(float), lat_all.to_numpy(float))
    long["cell_row"], long["cell_col"] = r1k, c1k
    with rasterio.open(CLIM / "baseline_18.tif") as ds:
        arr = ds.read()
    for i, name in enumerate(BIOS):
        long[name] = arr[i][r1k, c1k]
    long["tri"] = np.nan
    long["aspect"] = np.nan
    long["dtb"] = np.nan
    long["ph"] = np.nan
    long["cfvo"] = np.nan
    long["sand"] = np.nan
    long["silt"] = np.nan
    long["tn"] = np.nan
    long["clay"] = np.nan
    long["soc"] = np.nan

    # event-level weights: one unit per event spread over years and controls
    long["n_year"] = long.groupby("site_id").offset.transform("size")
    long.loc[long.offset != -1, "sample_weight"] = \
        long.loc[long.offset != -1, "sample_weight"] / long.loc[long.offset != -1, "n_year"]
    long["Y"] = long["fire_year"]
    long["grid_id"] = long.site_id.astype(str) + "_" + long.year.astype(str)
    long["coverage_fraction"] = 1.0
    order = ["grid_id", "site_id", "pair_id", "event_id", "Y", "fire_year", "year", "offset",
             "fire_status", "forest_type_pre", "observed_npp", "sample_weight",
             "coverage_fraction", "fold_id", "cohort", "cell_row", "cell_col"] + BIOS + STATIC + \
            ["tri", "aspect", "dtb", "ph", "cfvo", "sand", "silt", "tn", "clay", "soc"]
    long[order].to_parquet(TRAIN / "train_point.parquet", index=False)
    print(f"point training rows {len(long)}, sites {long.site_id.nunique()}", flush=True)
    print(long.groupby(["fire_status", "offset"]).size().to_string(), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ledger", "match", "train"])
    args = ap.parse_args()
    return dict(ledger=stage_ledger, match=stage_match, train=stage_train)[args.stage]()


if __name__ == "__main__":
    sys.exit(main())
