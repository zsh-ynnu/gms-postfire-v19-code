"""Run the locked models for the baseline, the six future runs and the 30 GCM runs.

Stages
  sites   predict NPP(Y-1..Y+5) for every burned event and matched control
  stats   RRI, delta RRI, paired net effects, period contrasts, block bootstrap
  gcm     the same for the 30 single-GCM climate runs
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
CLIM = RUN / "01_climate"
STACKS = CLIM / "stacks"
WINDOWS = CLIM / "windows"
TRAIN = RUN / "04_train"
MODELS = RUN / "05_models"
EV = RUN / "02_events"
SCEN = RUN / "06_scenarios"
STAT = RUN / "07_stats"
G1K = RUN / "03_grids" / "grid1k"
BIOS = ["bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9", "bio10",
        "bio11", "bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18", "bio19"]
STATIC = ["elev", "slope", "tri", "aspect", "dtb", "ph", "cfvo", "sand", "silt", "tn", "clay", "soc"]
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
SSPS = ["ssp126", "ssp370", "ssp585"]
PERIODS = {"2060": "2041-2070", "2100": "2071-2100"}
ENSEMBLE_RUNS = ["baseline"] + [f"{tag}_{ssp}" for tag in PERIODS for ssp in SSPS]
NPP_SCALE = 0.0001


def load_models(scale: str):
    import joblib
    path = MODELS / f"models_{scale}.joblib"
    if not path.exists():
        raise SystemExit(f"missing {path}; run fit_models.py first")
    return joblib.load(path)


def read_static(cells: pd.DataFrame) -> pd.DataFrame:
    """Static predictors at 1 km cells."""
    out = pd.DataFrame(index=cells.index)
    with rasterio.open(G1K / "1km_static.tif") as ds:
        names = [ds.descriptions[i] or f"b{i+1}" for i in range(ds.count)]
        for name in STATIC:
            arr = ds.read(names.index(name) + 1)
            out[name] = arr[cells.cell_row.to_numpy(), cells.cell_col.to_numpy()]
    return out


def read_climate(world: str, cells: pd.DataFrame) -> pd.DataFrame:
    """18 CHELSA variables at 1 km cells for one run."""
    rows = cells.cell_row.to_numpy()
    cols = cells.cell_col.to_numpy()
    out = pd.DataFrame(index=cells.index)
    stack = STACKS / f"{world}_18.tif"
    if stack.exists():
        with rasterio.open(stack) as ds:
            for i, name in enumerate(BIOS, start=1):
                out[name] = ds.read(i)[rows, cols]
        return out
    folder = WINDOWS / world
    for name in BIOS:
        with rasterio.open(folder / f"{name}.tif") as ds:
            out[name] = ds.read(1)[rows, cols]
    return out


def predict_run(models: dict, cells: pd.DataFrame, climate: pd.DataFrame,
                static: pd.DataFrame, status: np.ndarray, ages=(1, 2, 3, 4, 5)) -> pd.DataFrame:
    """Predicted NPP(Y-1) and NPP(Y+1..Y+5) for the given cells."""
    feats_pre = models["feats_pre"]
    feats_post = models["feats_post"]
    base = pd.concat([climate[BIOS], static[STATIC]], axis=1)
    X = base.to_numpy(dtype=np.float32)
    pre = models["pre"].predict(X)
    out = {"npp_pre": pre}
    for age in ages:
        block = base.copy()
        block["age"] = float(age)
        block["fire_status"] = status.astype(float)
        Xp = block[feats_post].to_numpy(dtype=np.float32)
        out[f"npp_y{age}"] = models["post"].predict(Xp)
    return pd.DataFrame(out)


def rri_table(pred: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=pred.index)
    out["npp_pre"] = pred["npp_pre"]
    for age in range(1, 6):
        out[f"npp_y{age}"] = pred[f"npp_y{age}"]
        out[f"rri_y{age}"] = 100 * pred[f"npp_y{age}"] / pred["npp_pre"]
    out["rri5"] = out[[f"rri_y{a}" for a in range(1, 6)]].mean(axis=1)
    return out


def load_sites() -> pd.DataFrame:
    events = pd.read_csv(EV / "event_registry.csv")
    matches = pd.read_csv(EV / "control_matches.csv")
    folds = pd.read_csv(EV / "fold_assignment.csv")
    events = events.merge(folds[["event_id", "fold_id"]], on="event_id", how="left")
    controls = matches[["event_id", "cell_row", "cell_col", "weight", "fire_year",
                        "cohort", "forest_type_pre"]].copy()
    controls["fire_status"] = 0
    controls["site_id"] = (controls["cohort"] + "_c_" + controls["cell_row"].astype(str) + "_" +
                           controls["cell_col"].astype(str) + "_" + controls.index.astype(str))
    controls["fold_id"] = controls["event_id"].map(
        events.set_index("event_id").fold_id.to_dict())
    burned = events[["event_id", "cell_row", "cell_col", "fire_year", "cohort",
                     "forest_type_pre", "fold_id"]].copy()
    burned["fire_status"] = 1
    burned["site_id"] = burned["event_id"]
    burned["weight"] = 1.0
    sites = pd.concat([burned, controls], ignore_index=True)
    sites["row_key"] = np.arange(len(sites))
    return sites


def load_sites_point() -> pd.DataFrame:
    """Sites for the point-level fallback: ledger events plus matched controls."""
    pts = pd.read_csv(EV / "point_ledger.csv")
    main = pts[pts.status == "main"].copy()
    con = pd.read_csv(EV / "point_controls.csv")
    tr = pd.read_parquet(TRAIN / "train_point.parquet")
    tr = tr[["site_id", "pair_id", "fold_id", "fire_status", "forest_type_pre",
             "Y", "cell_row", "cell_col"]]
    tr = tr.drop_duplicates("site_id")
    sites = tr.rename(columns={"Y": "fire_year"}).copy()
    sites["event_id"] = sites["pair_id"]
    sites["weight"] = 1.0
    ctrl_w = con.set_index("cand_id")["weight"]
    sites.loc[sites.fire_status == 0, "weight"] = sites.loc[sites.fire_status == 0, "site_id"].map(ctrl_w).values
    return sites.reset_index(drop=True)


def read_static_point(sites: pd.DataFrame) -> pd.DataFrame:
    """Static predictors for the point path come from the training table."""
    tr = pd.read_parquet(TRAIN / "train_point.parquet")
    tr = tr.drop_duplicates("site_id").set_index("site_id")
    out = pd.DataFrame(index=sites.index)
    for name in STATIC:
        out[name] = sites.site_id.map(tr[name]).values
    return out


def stage_sites(scale: str, worlds: list[str], sites_source: str = "grid") -> int:
    SCEN.mkdir(parents=True, exist_ok=True)
    models = load_models(scale)
    sites = load_sites_point() if sites_source == "point" else load_sites()
    static = read_static_point(sites) if sites_source == "point" else read_static(sites)
    status = sites.fire_status.to_numpy()
    frames = []
    for world in worlds:
        climate = read_climate(world, sites)
        pred = predict_run(models, sites, climate, static, status)
        rri = rri_table(pred)
        rri["site_id"] = sites.site_id.values
        rri["event_id"] = sites.event_id.values
        rri["fire_status"] = status
        rri["forest_type_pre"] = sites.forest_type_pre.values
        rri["fire_year"] = sites.fire_year.values
        rri["fold_id"] = sites.fold_id.values
        rri["weight"] = sites.weight.values
        rri["world"] = world
        rri["scale"] = scale
        frames.append(rri)
        print(f"{scale} {world}: predicted {len(rri)} sites", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(SCEN / f"site_rri_{scale}.parquet", index=False)
    print(f"wrote {SCEN / f'site_rri_{scale}.parquet'}", flush=True)
    return 0


def summarise(sites: pd.DataFrame) -> pd.DataFrame:
    """Event-level five-year RRI by world, status and forest type."""
    grouped = sites.groupby(["world", "fire_status", "forest_type_pre"]).apply(
        lambda g: pd.Series(dict(
            n_sites=len(g),
            n_events=g.event_id.nunique(),
            rri5=np.average(g.rri5, weights=g.weight),
            rri5_median=float(np.median(g.rri5)),
            rri_y1=np.average(g.rri_y1, weights=g.weight),
            rri_y5=np.average(g.rri_y5, weights=g.weight),
            npp_pre=float(np.mean(g.npp_pre)) if "npp_pre" in g else np.nan,
        )), include_groups=False).reset_index()
    return grouped


def stage_stats(scale: str) -> int:
    STAT.mkdir(parents=True, exist_ok=True)
    sites = pd.read_parquet(SCEN / f"site_rri_{scale}.parquet")
    summary = summarise(sites)
    summary.to_csv(STAT / f"rri_summary_{scale}.csv", index=False)

    wide = sites.pivot_table(index=["site_id", "event_id", "fire_status", "forest_type_pre",
                                    "fire_year", "fold_id", "weight"],
                             columns="world", values="rri5").reset_index()
    for world in [c for c in wide.columns if c.startswith(("2060", "2100"))]:
        wide[f"delta_{world}"] = wide[world] - wide["baseline"]
    # paired net effect: burned delta minus control delta, per event
    melted = sites.pivot_table(index=["event_id", "site_id", "fire_status", "forest_type_pre",
                                      "fire_year", "fold_id", "weight"],
                               columns="world", values="rri5").reset_index()
    for world in [c for c in melted.columns if c.startswith(("2060", "2100"))]:
        melted[f"d_{world}"] = melted[world] - melted["baseline"]
    net = melted.groupby(["event_id", "fire_status"]).apply(
        lambda g: pd.Series({f"d_{w}": np.average(g[f"d_{w}"], weights=g.weight)
                             for w in [c[2:] for c in melted.columns if c.startswith("d_")]}),
        include_groups=False).reset_index()
    netw = net.pivot_table(index="event_id", columns="fire_status",
                           values=[c for c in net.columns if c.startswith("d_")])
    netw.columns = [f"{a}_{b}" for a, b in netw.columns]
    netw = netw.reset_index()
    meta = sites.drop_duplicates("event_id")[["event_id", "forest_type_pre", "fire_year", "fold_id"]]
    netw = netw.merge(meta, on="event_id", how="left")
    for world in [c[2:] for c in melted.columns if c.startswith("d_")]:
        netw[f"net_{world}"] = netw[f"d_{world}_1"] - netw[f"d_{world}_0"]
    netw.to_csv(STAT / f"paired_net_by_event_{scale}.csv", index=False)

    # period contrast 2100 - 2060 within the same SSP
    period = []
    for ssp in SSPS:
        for t, g in netw.groupby("forest_type_pre"):
            period.append(dict(period_contrast="2100_minus_2060", ssp=ssp, forest_type=int(t),
                               net_change=float((g[f"net_2100_{ssp}"] - g[f"net_2060_{ssp}"]).mean()),
                               n_events=int(len(g))))
    pd.DataFrame(period).to_csv(STAT / f"period_contrast_net_{scale}.csv", index=False)

    # ---- spatial block bootstrap ----------------------------------------
    rng = np.random.default_rng(20261126)
    reps = 2000
    blocks = netw.fold_id.unique()
    rows = []
    for world in [c[2:] for c in melted.columns if c.startswith("d_")]:
        for status, g in melted.groupby("fire_status"):
            vals = g[f"d_{world}"].to_numpy()
            blocks_g = g.fold_id.to_numpy()
            uniq = np.unique(blocks_g)
            if len(uniq) < 2:
                continue
            means = []
            for _ in range(reps):
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                idx = np.concatenate([np.nonzero(blocks_g == b)[0] for b in pick])
                means.append(np.average(vals[idx], weights=g.weight.to_numpy()[idx]))
            rows.append(dict(world=world, fire_status=int(status), mean=float(np.mean(vals)),
                             lo=float(np.percentile(means, 2.5)),
                             hi=float(np.percentile(means, 97.5))))
    pd.DataFrame(rows).to_csv(STAT / f"bootstrap_delta_{scale}.csv", index=False)
    print(f"stats written for {scale}", flush=True)
    return 0


def stage_gcm(scale: str, sites_source: str = "grid") -> int:
    models = load_models(scale)
    sites = load_sites_point() if sites_source == "point" else load_sites()
    static = read_static_point(sites) if sites_source == "point" else read_static(sites)
    status = sites.fire_status.to_numpy()
    frames = []
    for tag, period in PERIODS.items():
        for ssp in SSPS:
            for gcm in GCMS:
                world = f"{tag}_{gcm}__{ssp}"
                try:
                    climate = read_climate(world, sites)
                except FileNotFoundError:
                    print(f"missing climate for {world}", flush=True)
                    continue
                pred = predict_run(models, sites, climate, static, status)
                rri = rri_table(pred)
                rri["site_id"] = sites.site_id.values
                rri["event_id"] = sites.event_id.values
                rri["fire_status"] = status
                rri["forest_type_pre"] = sites.forest_type_pre.values
                rri["fold_id"] = sites.fold_id.values
                rri["weight"] = sites.weight.values
                rri["world"] = world
                rri["gcm"] = gcm
                rri["ssp"] = ssp
                rri["period"] = tag
                frames.append(rri)
                print(f"{world}: ok", flush=True)
    if frames:
        out = pd.concat(frames, ignore_index=True)
        out.to_parquet(SCEN / f"site_rri_gcm_{scale}.parquet", index=False)
        print(f"wrote gcm table ({len(out)} rows)", flush=True)
    return 0


def stage_maps(scale: str, worlds: list[str]) -> int:
    """Predict the five-year RRI on the fixed burned-forest map support."""
    SCEN.mkdir(parents=True, exist_ok=True)
    cells = pd.read_parquet(RUN / "03_grids" / "map_cells_1k.parquet")
    models = load_models(scale)
    static = read_static(cells.rename(columns={}))
    status = np.ones(len(cells), dtype=int)
    frames = []
    for world in worlds:
        climate = read_climate(world, cells)
        pred = predict_run(models, cells, climate, static, status)
        rri = rri_table(pred)
        rri["cell_row"] = cells.cell_row.values
        rri["cell_col"] = cells.cell_col.values
        rri["fire_year"] = cells.fire_year.values
        rri["forest_type_pre"] = cells.forest_type_pre.values
        rri["world"] = world
        frames.append(rri[["cell_row", "cell_col", "fire_year", "forest_type_pre",
                           "world", "npp_pre", "rri_y1", "rri_y2", "rri_y3", "rri_y4",
                           "rri_y5", "rri5"]])
        print(f"map {world}: {len(rri)} cells", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(SCEN / f"map_rri_{scale}.parquet", index=False)
    print(f"wrote {SCEN / f'map_rri_{scale}.parquet'}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sites", "stats", "gcm", "maps"])
    ap.add_argument("--scale", default="1km")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--sites", default="grid", choices=["grid", "point"])
    args = ap.parse_args()
    worlds = args.worlds.split(",") if args.worlds else ENSEMBLE_RUNS
    if args.stage == "sites":
        return stage_sites(args.scale, worlds, args.sites)
    if args.stage == "stats":
        return stage_stats(args.scale)
    if args.stage == "gcm":
        return stage_gcm(args.scale, args.sites)
    if args.stage == "maps":
        return stage_maps(args.scale, worlds)
    return 2


if __name__ == "__main__":
    sys.exit(main())
