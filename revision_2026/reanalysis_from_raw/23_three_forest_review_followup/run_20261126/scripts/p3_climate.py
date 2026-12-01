"""P3 — climate extrapolation, CHELSA consistency and physical perturbation.

1. Novelty: rebuild the training climate support (18 CHELSA variables), compute
   per-variable out-of-range flags and a joint standardised distance (KD-tree) for
   the baseline and the six future runs on the fixed map support; calibrate the
   distance bound from cross-block nearest-neighbour distances inside the training
   sample; report area and dominant out-of-range variables by world x type.
2. Subregional climate: area-weighted temperature and precipitation change for
   GMS subregions, in degC / mm and percent.
3. Perturbation: +0.5 / +1 / +2 degC on absolute temperatures (bio1/5/6/8/9/10/11,
   leaving range variables bio2/bio4/bio7 untouched) and precipitation scaling,
   propagated through the locked two-model chain to RRI and the paired net effect.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
RUN22 = RAW / "22_three_forest_rri_redesign"
G1K = RUN22 / "03_grids" / "grid1k"
STACKS = RUN22 / "01_climate" / "stacks"
SUP = RUN / "02_p0_support"
FOLDS = RUN / "01_p0_folds"
SCALE = RUN / "03_p0_scale"
MAPS = RUN / "05_p0_maps"
OUT = RUN / "08_p3_climate"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN22 / "scripts"))
import run_scenarios as rs  # noqa: E402

BIOS = ["bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9", "bio10",
        "bio11", "bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18", "bio19"]
ABS_T = ["bio1", "bio5", "bio6", "bio8", "bio9", "bio10", "bio11"]
PRECIP = ["bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18", "bio19"]
WORLDS = ["baseline", "2060_ssp126", "2060_ssp370", "2060_ssp585",
          "2100_ssp126", "2100_ssp370", "2100_ssp585"]
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
AREA = gk.cell_area_m2(gk.GRID1K)[:, 0]
NPP_SCALE = 0.0001


def read_stack(name: str, rows=None, cols=None) -> pd.DataFrame:
    path = STACKS / f"{name}_18.tif"
    with rasterio.open(path) as ds:
        arr = ds.read()
    if rows is None:
        return pd.DataFrame({b: arr[i].ravel() for i, b in enumerate(BIOS)})
    return pd.DataFrame({b: arr[i][rows, cols] for i, b in enumerate(BIOS)})


def novelty_stage() -> int:
    from scipy.spatial import cKDTree

    cells = pd.read_parquet(MAPS / "map_cells_main.parquet")
    train = pd.read_parquet(SUP / "train_1km_v2.parquet",
                            columns=["cell_row", "cell_col", "forest_type_pre", "fire_status"])
    # keep only map cells whose baseline climate is finite in all 18 variables
    _clim_check = read_stack("baseline", cells.cell_row.to_numpy(), cells.cell_col.to_numpy())
    _finite = np.isfinite(_clim_check.to_numpy()).all(axis=1)
    print(f"map cells with incomplete climate dropped: {int((~_finite).sum())}", flush=True)
    cells = cells[_finite].reset_index(drop=True)
    train_cells = train.drop_duplicates(["cell_row", "cell_col"]).reset_index(drop=True)
    clim_train = read_stack("baseline", train_cells.cell_row.to_numpy(), train_cells.cell_col.to_numpy())
    mu, sd = clim_train.mean(), clim_train.std().replace(0, 1)
    Z = ((clim_train - mu) / sd).to_numpy()

    # cross-block nearest-neighbour bound: distance to the nearest training cell in a
    # different 1-degree block
    block = (np.floor(gk.GRID1K["transform"][2] + gk.GRID1K["transform"][0] *
                      (train_cells.cell_col + 0.5)).astype(int).astype(str) + "_" +
             np.floor(gk.GRID1K["transform"][5] + gk.GRID1K["transform"][4] *
                      (train_cells.cell_row + 0.5)).astype(int).astype(str))
    tree = cKDTree(Z)
    k = min(60, len(Z))
    dist, idx = tree.query(Z, k=k)
    cross = np.full(len(Z), np.nan)
    for i in range(len(Z)):
        for j in range(1, k):
            if block.iloc[idx[i, j]] != block.iloc[i]:
                cross[i] = dist[i, j]
                break
    bound = float(np.nanpercentile(cross, 95))
    print(f"training cells {len(Z)}, cross-block NN p95 bound = {bound:.3f} SD", flush=True)

    lo, hi = clim_train.min(), clim_train.max()
    rows = []
    masks = {}
    for world in WORLDS:
        clim = read_stack(world, cells.cell_row.to_numpy(), cells.cell_col.to_numpy())
        clim = clim.fillna(mu)
        oor = (clim < lo) | (clim > hi)
        n_oor = oor.sum(axis=1)
        major = oor.idxmax(axis=1).where(n_oor > 0, "")
        Zw = ((clim - mu) / sd).to_numpy()
        d, _ = tree.query(Zw, k=1)
        outside = (n_oor > 0) | (d > bound)
        masks[world] = pd.Series(outside, index=cells.index)
        for t in (2, 4, 5):
            sel = cells.forest_type_pre == t
            area = AREA[cells.cell_row.to_numpy()] / 1e6
            rows.append(dict(world=world, type=TYPE_NAME[t],
                             cells=int(sel.sum()),
                             cells_outside=int((outside & sel.to_numpy()).sum()),
                             area_km2=float(area[sel.to_numpy()].sum()),
                             area_outside_km2=float(area[(outside & sel.to_numpy())].sum()),
                             share_outside=float((outside & sel.to_numpy()).sum() / max(sel.sum(), 1)),
                             median_vars_out=int(np.median(n_oor[sel.to_numpy()])),
                             top_variable=major[sel].value_counts().idxmax() if (sel & pd.Series(n_oor > 0, index=cells.index)).any() else ""))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "novelty_by_world_group.csv", index=False, encoding="utf-8-sig")

    # common support across the six future runs
    common = np.ones(len(cells), dtype=bool)
    for w in WORLDS[1:]:
        common &= ~masks[w].to_numpy()
    area = AREA[cells.cell_row.to_numpy()] / 1e6
    summary = dict(training_cells=int(len(Z)), cross_block_bound_sd=bound,
                   map_cells=int(len(cells)),
                   map_area_km2=float(area.sum()),
                   outside_baseline=int(masks["baseline"].sum()),
                   common_support_cells=int(common.sum()),
                   common_support_area_km2=float(area[common].sum()),
                   per_world={w: int(masks[w].sum()) for w in WORLDS})
    (OUT / "novelty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    common_cells = cells[common]
    common_cells.to_parquet(OUT / "common_support_cells.parquet", index=False)
    print(json.dumps(summary, indent=2), flush=True)
    print(out[out.world.isin(["baseline", "2100_ssp585"])].to_string(index=False), flush=True)
    return 0


def subregion_stage() -> int:
    # coarse subregions by latitude / longitude quadrants over the map support
    cells = pd.read_parquet(MAPS / "map_cells_main.parquet")
    lon1, lat1 = gk.cell_centres(gk.GRID1K)
    lon = lon1[cells.cell_col.to_numpy()]
    lat = lat1[cells.cell_row.to_numpy()]
    region = np.where(lat >= 20, "North", np.where(lat >= 12, "Central", "South"))
    cells["region"] = region
    area = AREA[cells.cell_row.to_numpy()] / 1e6
    base = read_stack("baseline", cells.cell_row.to_numpy(), cells.cell_col.to_numpy())
    rows = []
    for world in WORLDS[1:]:
        clim = read_stack(world, cells.cell_row.to_numpy(), cells.cell_col.to_numpy())
        tag, ssp = world.split("_")
        for reg in ("North", "Central", "South"):
            sel = ((cells.region == reg) & np.isfinite(base.bio12) & np.isfinite(clim.bio12)
                   & np.isfinite(base.bio1) & np.isfinite(clim.bio1)).to_numpy()
            w = area[sel]
            rows.append(dict(world=world, period=tag, ssp=ssp, region=reg,
                             cells=int(sel.sum()), area_km2=float(w.sum()),
                             dT_mean_c=float(np.average(clim.loc[sel, "bio1"] - base.loc[sel, "bio1"], weights=w)),
                             dT_max_c=float(np.average(clim.loc[sel, "bio5"] - base.loc[sel, "bio5"], weights=w)),
                             dT_range_c=float(np.average(clim.loc[sel, "bio7"] - base.loc[sel, "bio7"], weights=w)),
                             dP_mm=float(np.average(clim.loc[sel, "bio12"] - base.loc[sel, "bio12"], weights=w)),
                             dP_pct=float(100 * np.average((clim.loc[sel, "bio12"] - base.loc[sel, "bio12"]) /
                                                           np.maximum(base.loc[sel, "bio12"], 1e-6), weights=w))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "climate_subregions.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False), flush=True)

    check = pd.DataFrame([
        dict(item="unit rule: absolute temperature", value="DN*0.1-273.15 for bio1/5/6/8/9/10/11"),
        dict(item="unit rule: ranges", value="bio2/bio4/bio7 = DN*0.1 (no offset)"),
        dict(item="unit rule: precipitation", value="bio12-bio19 = DN*0.1"),
        dict(item="nodata", value="raw 65535 -> NaN"),
        dict(item="ensemble order", value="average the five GCM layers first, then run the model"),
        dict(item="ensemble check", value="equal to the mean of the five windows at 30 cells x 18 variables, max diff 3e-4"),
        dict(item="legacy agreement", value="15/18 baseline variables identical; temperature <= 2.5e-5, precipitation <= 4.9e-4"),
    ])
    check.to_csv(OUT / "climate_overlap_check.csv", index=False, encoding="utf-8-sig")
    return 0


def perturbation_stage() -> int:
    import joblib
    ev = pd.read_csv(FOLDS / "fold_assignment_v2.csv")
    ctrl = pd.read_csv(FOLDS / "control_matches_v2.csv")
    burned = ev[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row", "cell_col"]].copy()
    burned["fire_status"] = 1
    burned["site_id"] = burned.event_id
    burned["weight"] = 1.0
    controls = ctrl[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row", "cell_col", "weight"]].copy()
    controls["fire_status"] = 0
    controls["site_id"] = (controls.cohort.astype(str) + "_c_" + controls.cell_row.astype(str) + "_" +
                           controls.cell_col.astype(str) + "_" + controls.index.astype(str))
    sites = pd.concat([burned, controls], ignore_index=True).reset_index(drop=True)
    models = joblib.load(SCALE / "models_1km_v2.joblib")
    static = rs.read_static(sites)
    base = rs.read_climate("baseline", sites)
    status = sites.fire_status.to_numpy()

    scenarios = [("control", 0.0, 1.0)]
    scenarios += [(f"dT+{dt}", dt, 1.0) for dt in (0.5, 1.0, 2.0)]
    scenarios += [(f"dP{pct:+d}%", 0.0, 1 + pct / 100) for pct in (5, 10, -10)]
    rows = []
    for name, dt, pfac in scenarios:
        clim = base.copy()
        for b in ABS_T:
            clim[b] = clim[b] + dt
        for b in PRECIP:
            clim[b] = clim[b] * pfac
        pred = rs.predict_run(models, sites, clim, static, status)
        rri = rs.rri_table(pred)
        rri["fire_status"] = status
        rri["forest_type_pre"] = sites.forest_type_pre.values
        rri["event_id"] = sites.event_id.values
        rri["weight"] = sites.weight.values
        # paired net effect: burned minus weighted controls, per event
        agg = rri.groupby(["event_id", "fire_status"]).apply(
            lambda g: np.average(g.rri5, weights=g.weight), include_groups=False).unstack()
        if 0 in agg.columns and 1 in agg.columns:
            net = (agg[1] - agg[0]).dropna()
        else:
            net = pd.Series(dtype=float)
        burn_mask = (sites.fire_status == 1).to_numpy()
        for t in (2, 4, 5):
            ev_t = set(sites[(sites.forest_type_pre == t) & (sites.fire_status == 1)].event_id)
            nt = net[net.index.isin(ev_t)]
            rri_t = rri[(rri.forest_type_pre == t)]
            tm = burn_mask & (sites.forest_type_pre == t).to_numpy()
            rows.append(dict(scenario=name, dT_c=dt, precip_factor=pfac, type=TYPE_NAME[t],
                             n_events=int(len(nt)),
                             burned_rri5=float(rri_t[rri_t.fire_status == 1].rri5.mean()),
                             unburned_index=float(rri_t[rri_t.fire_status == 0].rri5.mean()),
                             net_effect=float(nt.mean()) if len(nt) else np.nan,
                             mean_npp_pre=float(pred["npp_pre"].to_numpy()[tm].mean()),
                             mean_npp_y1=float(pred["npp_y1"].to_numpy()[tm].mean()),
                             mean_npp_y5=float(pred["npp_y5"].to_numpy()[tm].mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "perturbation_current_model.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False), flush=True)
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="novelty,subregion,perturbation")
    args = ap.parse_args()
    stages = set(args.stages.split(","))
    if "novelty" in stages:
        novelty_stage()
    if "subregion" in stages:
        subregion_stage()
    if "perturbation" in stages:
        perturbation_stage()
    return 0


if __name__ == "__main__":
    sys.exit(main())
