"""P0.1b — re-match controls inside the fold of their event.

Candidates are restricted to the 1-degree blocks that belong to the event's own
block group (the group that was assigned to a single fold), so a control cell can
only ever serve events of one fold.  Ranking rules are unchanged from RUN22.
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
G1K = RUN22 / "03_grids" / "grid1k"
OUT = RUN / "01_p0_folds"
OUT.mkdir(parents=True, exist_ok=True)
YEARS = list(range(2001, 2023))
H, W = gk.GRID1K["height"], gk.GRID1K["width"]

RULES = dict(dist_km=(1.0, 20.0), elev_m=200.0, slope_deg=5.0, pre_npp_rel=0.20,
             forest=0.80, type_share=0.80, npp_cov=0.90, max_controls=5)


def load_layer(path: Path, band: int) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(band)


def load_layers(events: pd.DataFrame) -> dict:
    idx = {y: i + 1 for i, y in enumerate(YEARS)}
    y_pre = sorted({int(y) - 1 for y in events.fire_year})
    y_burn = sorted({int(y) + k for y in events.fire_year for k in range(-2, 6)})
    y_npp = sorted({int(y) - 1 for y in events.fire_year} |
                   {int(y) + k for y in events.fire_year for k in range(1, 6)})
    d: dict = {"forest": {}, "f2": {}, "f4": {}, "f5": {}, "burn": {}, "npp": {}, "cov": {}}
    for y in [v for v in y_pre if v in idx]:
        for key, name in (("forest", "1km_forest_frac.tif"), ("f2", "1km_f2.tif"),
                          ("f4", "1km_f4.tif"), ("f5", "1km_f5.tif")):
            d[key][y] = load_layer(G1K / name, idx[y])
    for y in sorted(set(y_burn) & set(idx)):
        d["burn"][y] = load_layer(G1K / "1km_burn_frac.tif", idx[y]) > 0
    for y in sorted(set(y_npp) & set(idx)):
        d["npp"][y] = load_layer(G1K / "1km_npp.tif", idx[y]).astype(np.float32)
        d["cov"][y] = load_layer(G1K / "1km_nppcov_forest.tif", idx[y])
    with rasterio.open(G1K / "1km_static.tif") as ds:
        names = [ds.descriptions[i] for i in range(ds.count)]
        d["elev"] = ds.read(names.index("elev") + 1)
        d["slope"] = ds.read(names.index("slope") + 1)
    with rasterio.open(G1K / "1km_country.tif") as ds:
        d["country"] = ds.read(1)
    return d


def haversine(lon1, lat1, lon2, lat2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = (np.sin((p2 - p1) / 2) ** 2 +
         np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * np.arcsin(np.sqrt(a))


def main() -> int:
    ev = pd.read_csv(OUT / "fold_assignment_v2.csv")
    print(f"events {len(ev)}", flush=True)
    d = load_layers(ev)
    a, _, c, _, e, f = gk.GRID1K["transform"]
    lon_c = c + a * (np.arange(W) + 0.5)
    lat_c = f + e * (np.arange(H) + 0.5)

    # block -> block group -> fold, from the events
    block_group = {(int(l), int(b)): g for b, l, g in
                   zip(ev.block_lon, ev.block_lat, ev.block_group)}
    fold_of_group = ev.drop_duplicates("block_group").set_index("block_group").fold_id_v2.to_dict()
    # raster of the block-group id, built once for the whole 1 km grid
    BLK = np.full((H, W), -1, dtype=np.int32)
    lat_block = np.floor(lat_c).astype(int)
    lon_block = np.floor(lon_c).astype(int)
    for (bl, bo), gid in block_group.items():
        rsel = np.nonzero(lat_block == bl)[0]
        csel = np.nonzero(lon_block == bo)[0]
        if len(rsel) and len(csel):
            BLK[np.ix_(rsel, csel)] = gid

    rows = []
    pad = int(np.ceil(0.20 / 0.0083333333))
    for rec in ev.itertuples():
        r, c_, y, t = int(rec.cell_row), int(rec.cell_col), int(rec.fire_year), int(rec.forest_type_pre)
        g = int(rec.block_group)
        r0, r1 = max(0, r - pad), min(H, r + pad + 1)
        c0, c1 = max(0, c_ - pad), min(W, c_ + pad + 1)
        if r1 - r0 < 3 or c1 - c0 < 3:
            continue
        win = (slice(r0, r1), slice(c0, c1))
        yy, xx = np.mgrid[r0:r1, c0:c1]
        # only cells whose own 1-degree block belongs to this event's block group
        in_group = (BLK[win] == g)
        dist = haversine(lon_c[c_], lat_c[r], lon_c[xx], lat_c[yy])

        forest = d["forest"][y - 1][win] / 100.0
        tfrac = {2: d["f2"], 4: d["f4"], 5: d["f5"]}[t][y - 1][win] / 100.0
        unburned = np.ones(dist.shape, dtype=bool)
        for k in range(-2, 6):
            yr = y + k
            if yr in d["burn"]:
                unburned &= ~d["burn"][yr][win]
        npp_ok = np.ones(dist.shape, dtype=bool)
        for yr in [y - 1] + [y + k for k in range(1, 6)]:
            if yr in d["npp"]:
                npp_ok &= (d["npp"][yr][win] > 0) & (d["cov"][yr][win] >= 100 * RULES["npp_cov"])
            else:
                npp_ok &= False
        elev_c = d["elev"][win]
        slope_c = d["slope"][win]
        country_c = d["country"][win]
        elev0, slope0, country0 = d["elev"][r, c_], d["slope"][r, c_], d["country"][r, c_]
        pre_years = [yr for yr in (y - 2, y - 3) if yr in d["npp"]]
        if not pre_years:
            continue
        pre_c = np.nanmean([d["npp"][yr][win] for yr in pre_years], axis=0)
        pre0 = np.nanmean([d["npp"][yr][r, c_] for yr in pre_years])
        if not np.isfinite(pre0) or pre0 <= 0:
            continue

        ok = (in_group & (dist >= RULES["dist_km"][0]) & (dist <= RULES["dist_km"][1]) &
              (country_c == country0) & (forest >= RULES["forest"]) &
              (tfrac >= RULES["type_share"]) & unburned & npp_ok &
              (np.abs(elev_c - elev0) <= RULES["elev_m"]) &
              (np.abs(slope_c - slope0) <= RULES["slope_deg"]) &
              np.isfinite(pre_c) & (np.abs(pre_c / pre0 - 1) <= RULES["pre_npp_rel"]))
        if not ok.any():
            continue
        okf = np.asarray(ok).ravel()
        idx = np.nonzero(okf)[0]
        width = c1 - c0
        rr, cc = idx // width, idx % width
        cand = pd.DataFrame(dict(
            event_id=rec.event_id, cohort=rec.cohort, fire_year=y,
            forest_type_pre=t, fold_id_v2=int(rec.fold_id_v2), block_group=g,
            cell_row=(r0 + rr), cell_col=(c0 + cc),
            dist_km=np.asarray(dist).ravel()[idx],
            elev=np.asarray(elev_c).ravel()[idx],
            slope=np.asarray(slope_c).ravel()[idx],
            pre_npp=np.asarray(pre_c).ravel()[idx]))
        cand["elev_diff"] = cand.elev - elev0
        cand["slope_diff"] = cand.slope - slope0
        cand["pre_ratio"] = cand.pre_npp / pre0
        z = np.zeros(len(cand))
        for col in ("dist_km", "elev_diff", "slope_diff", "pre_npp"):
            v = cand[col].to_numpy(float)
            sd = np.nanstd(v)
            if sd > 0:
                z += ((v - np.nanmean(v)) / sd) ** 2
        cand["match_distance"] = np.sqrt(z)
        cand = cand.sort_values(["match_distance", "cell_row", "cell_col"]).head(RULES["max_controls"])
        cand["weight"] = 1.0 / len(cand)
        rows.append(cand)

    matches = pd.concat(rows, ignore_index=True)
    matches["cell_key"] = matches.cell_row.astype(str) + "_" + matches.cell_col.astype(str)
    matches.to_csv(OUT / "control_matches_v2.csv", index=False, encoding="utf-8-sig")

    # ---- post-match audit -------------------------------------------------
    ev_fold = dict(zip(ev.event_id, ev.fold_id_v2))
    matches["fold"] = matches.event_id.map(ev_fold)
    shared = matches.groupby("cell_key").fold.nunique()
    summary = dict(events=int(len(ev)), matched_events=int(matches.event_id.nunique()),
                   controls=int(len(matches)),
                   controls_per_event=float(matches.groupby("event_id").size().mean()),
                   control_cells=int(matches.cell_key.nunique()),
                   control_cells_cross_fold=int((shared > 1).sum()),
                   fold_balance={str(k): int(v) for k, v in
                                 matches.drop_duplicates("event_id").fold.value_counts().sort_index().items()},
                   controls_by_type={str(k): int(v) for k, v in
                                     matches.drop_duplicates("cell_key").forest_type_pre.value_counts().items()})
    (OUT / "control_match_v2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
