"""Match unburned forest controls to every burned event on the 1 km lattice.

Rules (pre-registered, see run_config.yml):
  same country, same pre-fire forest type, same reference year Y
  window Y-2..Y+5 without any detected fire
  distance 1-20 km, elevation within 200 m, slope within 5 degrees,
  pre-fire NPP (Y-2 or earlier) within +-20 %
  candidates ranked by the standardised covariate distance, at most five kept,
  event weight 1 split across the retained controls.

Outputs under 02_events/
  control_matches.csv
  matching_balance.csv
  fold_assignment.csv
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
OUT = RUN / "02_events"
YEARS = list(range(2001, 2023))
H, W = gk.GRID1K["height"], gk.GRID1K["width"]

RULES = dict(dist_km=(1.0, 20.0), elev_m=200.0, slope_deg=5.0, pre_npp_rel=0.20,
             forest=0.80, type_share=0.80, npp_cov=0.90, max_controls=5,
             window_pad_deg=0.20, folds=5, block_deg=1.0, seed=20261126)


def load_layer(path: Path, band: int) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(band)


def load_all(events: pd.DataFrame) -> dict:
    """Load only the years the events can need."""
    y_pre = sorted({int(y) - 1 for y in events.fire_year})
    y_burn = sorted({int(y) + k for y in events.fire_year for k in range(-2, 6)})
    y_npp = sorted({int(y) - 1 for y in events.fire_year} |
                   {int(y) + k for y in events.fire_year for k in range(1, 6)})
    idx = {y: i + 1 for i, y in enumerate(YEARS)}
    d: dict = {"forest": {}, "f2": {}, "f4": {}, "f5": {}, "burn": {}, "npp": {},
               "cov": {}, "burn_native": {}}
    for y in y_pre:
        if y in idx:
            for key, name in (("forest", "1km_forest_frac.tif"), ("f2", "1km_f2.tif"),
                              ("f4", "1km_f4.tif"), ("f5", "1km_f5.tif")):
                d[key][y] = load_layer(G1K / name, idx[y])
    for y in sorted(set(y_burn) & set(YEARS)):
        d["burn"][y] = load_layer(G1K / "1km_burn_frac.tif", idx[y]) > 0
    for y in sorted(set(y_npp) & set(YEARS)):
        d["npp"][y] = load_layer(G1K / "1km_npp.tif", idx[y]).astype(np.float32)
        d["cov"][y] = load_layer(G1K / "1km_nppcov_forest.tif", idx[y])
    with rasterio.open(G1K / "1km_static.tif") as ds:
        names = [ds.descriptions[i] for i in range(ds.count)]
        d["elev"] = ds.read(names.index("elev") + 1)
        d["slope"] = ds.read(names.index("slope") + 1)
    with rasterio.open(G1K / "1km_country.tif") as ds:
        d["country"] = ds.read(1)
    d["years"] = idx
    return d


def cell_centres(lon0=92.0, lat0=29.0) -> tuple[np.ndarray, np.ndarray]:
    a, _, c, _, e, f = gk.GRID1K["transform"]
    return (c + a * (np.arange(W) + 0.5), f + e * (np.arange(H) + 0.5))


LON, LAT = cell_centres()


def haversine(lon1, lat1, lon2, lat2) -> np.ndarray:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def main() -> int:
    ev = pd.read_csv(OUT / "event_registry.csv")
    print(f"events: {len(ev)}", flush=True)
    d = load_all(ev)
    idx = d["years"]

    rows = []
    pad = int(np.ceil(RULES["window_pad_deg"] / 0.0083333333))
    for rec in ev.itertuples():
        r, c, y, t = int(rec.cell_row), int(rec.cell_col), int(rec.fire_year), int(rec.forest_type_pre)
        r0, r1 = max(0, r - pad), min(H, r + pad + 1)
        c0, c1 = max(0, c - pad), min(W, c + pad + 1)
        if r1 - r0 < 3 or c1 - c0 < 3:
            continue
        win = (slice(r0, r1), slice(c0, c1))
        yy, xx = np.mgrid[r0:r1, c0:c1]
        dist = haversine(LON[c], LAT[r], LON[xx], LAT[yy]).ravel()

        forest = d["forest"][y - 1][win].ravel() / 100.0
        tfrac = {2: d["f2"], 4: d["f4"], 5: d["f5"]}[t][y - 1][win].ravel() / 100.0
        unburned = np.ones(dist.shape, dtype=bool)
        for k in range(-2, 6):
            yr = y + k
            if yr in d["burn"]:
                unburned &= ~d["burn"][yr][win].ravel()
        npp_ok = np.ones(dist.shape, dtype=bool)
        for yr in [y - 1] + [y + k for k in range(1, 6)]:
            if yr in d["npp"]:
                npp_ok &= (d["npp"][yr][win].ravel() > 0) & (d["cov"][yr][win].ravel() >= 100 * RULES["npp_cov"])
            else:
                npp_ok &= False
        elev_c = d["elev"][win].ravel()
        slope_c = d["slope"][win].ravel()
        country_c = d["country"][win].ravel()
        elev0 = d["elev"][r, c]
        slope0 = d["slope"][r, c]
        country0 = d["country"][r, c]
        # pre-fire NPP for matching must precede the label year
        pre_years = [yr for yr in (y - 2, y - 3) if yr in d["npp"]]
        if pre_years:
            pre_c = np.nanmean([d["npp"][yr][win].ravel() for yr in pre_years], axis=0)
            pre0 = np.nanmean([d["npp"][yr][r, c] for yr in pre_years])
        else:
            pre_c = np.full(dist.shape, np.nan)
            pre0 = np.nan

        ok = ((dist >= RULES["dist_km"][0]) & (dist <= RULES["dist_km"][1]) &
              (country_c == country0) & (forest >= RULES["forest"]) &
              (tfrac >= RULES["type_share"]) & unburned & npp_ok &
              (np.abs(elev_c - elev0) <= RULES["elev_m"]) &
              (np.abs(slope_c - slope0) <= RULES["slope_deg"]))
        if np.isfinite(pre0) and pre0 > 0:
            ok &= np.isfinite(pre_c) & (np.abs(pre_c / pre0 - 1) <= RULES["pre_npp_rel"])
        if not ok.any():
            continue
        idx = np.nonzero(ok)[0]
        width = c1 - c0
        rr = idx // width
        cc = idx % width
        cand = pd.DataFrame(dict(
            ev_row=r, ev_col=c, cell_row=(r0 + rr), cell_col=(c0 + cc),
            dist_km=dist[idx], elev=elev_c[idx], slope=slope_c[idx],
            pre_npp=pre_c[idx]))
        cand["elev_diff"] = cand.elev - elev0
        cand["slope_diff"] = cand.slope - slope0
        cand["pre_ratio"] = cand.pre_npp / pre0 if pre0 else np.nan
        # standardised covariate distance, ties broken by cell id
        z = np.zeros(len(cand))
        for col, weight in (("dist_km", 1.0), ("elev_diff", 1.0), ("slope_diff", 1.0), ("pre_npp", 1.0)):
            v = cand[col].to_numpy(dtype=float)
            sd = np.nanstd(v)
            z += weight * ((v - np.nanmean(v)) / sd) ** 2 if sd > 0 else 0.0
        cand["match_distance"] = np.sqrt(z)
        cand = cand.sort_values(["match_distance", "cell_row", "cell_col"]).head(RULES["max_controls"])
        cand["weight"] = 1.0 / len(cand)
        cand["event_id"] = rec.event_id
        cand["fire_year"] = y
        cand["cohort"] = rec.cohort
        cand["forest_type_pre"] = t
        rows.append(cand)

    matches = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    matches.to_csv(OUT / "control_matches.csv", index=False, encoding="utf-8-sig")

    # ---- balance ----------------------------------------------------------
    burned = ev[["event_id", "fire_year", "forest_type_pre", "cell_row", "cell_col"]].copy()
    burned = burned.rename(columns={"cell_row": "row", "cell_col": "col"})
    with rasterio.open(G1K / "1km_static.tif") as ds:
        names = [ds.descriptions[i] for i in range(ds.count)]
        elev = ds.read(names.index("elev") + 1)
        slope = ds.read(names.index("slope") + 1)
    burned["elev"] = elev[burned.row.to_numpy(), burned.col.to_numpy()]
    burned["slope"] = slope[burned.row.to_numpy(), burned.col.to_numpy()]
    pre_band = {}
    with rasterio.open(G1K / "1km_npp.tif") as ds:
        for y in sorted(ev.fire_year.unique()):
            for yy in (y - 2, y - 3):
                if 2001 <= yy <= 2022:
                    pre_band[yy] = ds.read(YEARS.index(yy) + 1)
    burned["pre_npp"] = [pre_band.get(y - 2, pre_band.get(y - 3))[r, c]
                         for y, r, c in zip(burned.fire_year, burned.row, burned.col)]
    if len(matches):
        ctrl = matches.groupby("event_id").agg(n=("cell_row", "size"),
                                               dist_km=("dist_km", "mean"),
                                               elev_diff=("elev_diff", "mean"),
                                               slope_diff=("slope_diff", "mean"),
                                               pre_ratio=("pre_ratio", "mean")).reset_index()
        ctrl_elev = matches.groupby("event_id").elev.mean()
        bal = burned.merge(ctrl, on="event_id", how="left")
        bal["ctrl_elev"] = bal.event_id.map(ctrl_elev)
    else:
        bal = burned.copy()
        bal["n"] = 0
    summary = []
    for t, g in bal.groupby("forest_type_pre"):
        summary.append(dict(forest_type=t, n_events=len(g), matched=int((g.n > 0).sum()),
                            matched_share=float((g.n > 0).mean()),
                            elev_burned=float(g.elev.mean()), elev_control=float(g.ctrl_elev.mean()),
                            slope_burned=float(g.slope.mean()),
                            pre_npp_burned=float(g.pre_npp.mean()),
                            mean_controls=float(g.n.mean())))
    pd.DataFrame(summary).to_csv(OUT / "matching_balance.csv", index=False, encoding="utf-8-sig")

    # ---- fold assignment (1 degree blocks, stratified by type) ------------
    rng = np.random.default_rng(RULES["seed"])
    ev2 = ev.copy()
    ev2["block_lon"] = np.floor(ev2.lon / RULES["block_deg"]).astype(int)
    ev2["block_lat"] = np.floor(ev2.lat / RULES["block_deg"]).astype(int)
    blocks = ev2[["block_lon", "block_lat", "forest_type_pre"]].drop_duplicates()
    # order blocks by a seeded permutation, then deal folds round-robin inside each type
    fold_of: dict = {}
    for t, g in blocks.groupby("forest_type_pre"):
        g = g.sample(frac=1.0, random_state=RULES["seed"]).reset_index(drop=True)
        for i, row in g.iterrows():
            fold_of[(row.block_lon, row.block_lat)] = i % RULES["folds"] + 1
    ev2["fold_id"] = [fold_of[(a, b)] for a, b in zip(ev2.block_lon, ev2.block_lat)]
    ev2[["event_id", "site_id", "cohort", "fire_year", "forest_type_pre", "fold_id",
         "block_lon", "block_lat"]].to_csv(OUT / "fold_assignment.csv", index=False,
                                           encoding="utf-8-sig")

    stats = dict(events=int(len(ev)), matched_events=int((bal.n > 0).sum()),
                 controls=int(len(matches)),
                 controls_per_event=float(bal.loc[bal.n > 0, "n"].mean()) if len(bal) else 0.0,
                 folds=ev2.fold_id.value_counts().sort_index().to_dict(),
                 by_type=bal.groupby("forest_type_pre").size().to_dict())
    (OUT / "matching_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
