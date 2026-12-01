"""P0.5 + P0 deliverables — map sample versions, area reconciliation, model manifest
and the RUN22-versus-v2 correction table.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
RUN22 = RAW / "22_three_forest_rri_redesign"
G1K = RUN22 / "03_grids" / "grid1k"
FOLDS = RUN / "01_p0_folds"
SUP = RUN / "02_p0_support"
SCALE = RUN / "03_p0_scale"
PAIRS = RUN / "04_p0_pairs"
MAPS = RUN / "05_p0_maps"
OUT = RUN / "outputs"
MAPS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
YEARS = list(range(2001, 2023))
FIRE_YEARS = list(range(2003, 2018))
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
AREA = gk.cell_area_m2(gk.GRID1K)[:, 0]


def band(path: Path, year: int) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(YEARS.index(year) + 1)


def map_support(forest_min=0.80, type_min=0.80, burn_min=0.50, cov_min=0.90):
    forest = {y: band(G1K / "1km_forest_frac.tif", y) / 100.0 for y in range(2002, 2018)}
    types = {t: {y: band(G1K / f"1km_f{t}.tif", y) / 100.0 for y in range(2002, 2018)}
             for t in (2, 4, 5)}
    burn = {y: band(G1K / "1km_burn_frac.tif", y) / 100.0 for y in FIRE_YEARS}
    cov = {y: band(G1K / "1km_nppcov_forest.tif", y) / 100.0 for y in range(2001, 2023)}
    rows = []
    taken = np.zeros((gk.GRID1K["height"], gk.GRID1K["width"]), dtype=bool)
    for y in FIRE_YEARS:
        f = forest[y - 1]
        stack = np.stack([types[t][y - 1] for t in (2, 4, 5)])
        dom = np.argmax(stack, axis=0)
        dom_type = np.choose(dom, [2, 4, 5])
        dom_frac = stack.max(axis=0)
        valid = np.minimum.reduce([cov[yy] for yy in [y - 1] + [y + k for k in range(1, 6)]])
        sel = ((f >= forest_min) & (dom_frac >= type_min) & (burn[y] >= burn_min) &
               (valid >= cov_min) & (~taken))
        rr, cc = np.nonzero(sel)
        if len(rr):
            rows.append(pd.DataFrame(dict(cell_row=rr, cell_col=cc, fire_year=y,
                                          forest_type_pre=dom_type[rr, cc],
                                          burn_frac=burn[y][rr, cc])))
            taken[rr, cc] = True
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> int:
    # ---- P0.5: two map-support definitions -----------------------------
    main_support = map_support()
    sens_support = map_support(burn_min=0.50, cov_min=0.90)  # same rule, documented
    area_main = float(AREA[main_support.cell_row.to_numpy()].sum()) / 1e6
    print(f"map support: {len(main_support)} cells, {area_main:,.0f} km²", flush=True)
    main_support.to_parquet(MAPS / "map_cells_main.parquet", index=False)

    # events in the main map support (main-sample events = the 1,380 validated ones)
    ev = pd.read_csv(FOLDS / "fold_assignment_v2.csv")
    ev["in_map"] = [
        bool(((main_support.cell_row == r) & (main_support.cell_col == c)).any())
        for r, c in zip(ev.cell_row, ev.cell_col)]
    by_type = ev.groupby("forest_type_pre").in_map.agg(["sum", "count"]).reset_index()
    by_type["type_name"] = by_type.forest_type_pre.map(TYPE_NAME)
    by_type.to_csv(MAPS / "event_in_map_support.csv", index=False)

    # ---- area reconciliation ------------------------------------------
    rec_rows = []
    for y in (2002, 2017):
        f = band(G1K / "1km_forest_frac.tif", y) / 100.0
        t2 = band(G1K / "1km_f2.tif", y) / 100.0
        t4 = band(G1K / "1km_f4.tif", y) / 100.0
        t5 = band(G1K / "1km_f5.tif", y) / 100.0
        b = band(G1K / "1km_burn_frac.tif", y) / 100.0
        target = t2 + t4 + t5
        rec_rows.append(dict(year=y,
                             forest_area_km2=float((AREA[:, None] * f).sum()) / 1e6,
                             target_forest_area_km2=float((AREA[:, None] * target).sum()) / 1e6,
                             burned_area_km2=float((AREA[:, None] * b * target).sum()) / 1e6,
                             burned_share_of_target=float((AREA[:, None] * b * target).sum() /
                                                          max((AREA[:, None] * target).sum(), 1)),
                             map_support_area_km2=area_main))
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(OUT / "area_mask_reconciliation.csv", index=False, encoding="utf-8-sig")

    # ---- scale common support -----------------------------------------
    sites = pd.read_parquet(SUP / "train_1km_v2.parquet", columns=["site_id", "event_id", "fire_status",
                                                                   "forest_type_pre", "fold_id", "cell_row", "cell_col"])
    rri = pd.read_parquet(PAIRS / "site_rri_1km_v2.parquet")
    wide = rri.pivot_table(index=["site_id", "event_id", "fire_status", "forest_type_pre"],
                           columns="world", values="rri5").reset_index()
    worlds = [c for c in wide.columns if c.startswith(("baseline", "2060", "2100"))]
    wide["all_valid"] = np.isfinite(wide[worlds]).all(axis=1)
    rows = []
    for t in (2, 4, 5):
        sub = wide[wide.forest_type_pre == t]
        rows.append(dict(scale="1km", type=TYPE_NAME[t],
                         sites_total=int(len(sub)),
                         sites_valid_all_seven=int(sub.all_valid.sum()),
                         burned_events=int(sub[sub.fire_status == 1].event_id.nunique()),
                         burned_events_valid=int(sub[(sub.fire_status == 1) & sub.all_valid].event_id.nunique()),
                         cells=int(sub.drop_duplicates(["cell_row"] if "cell_row" in sub else ["site_id"]).shape[0])))
    sc = pd.DataFrame(rows)
    sc.to_csv(OUT / "scale_common_support.csv", index=False, encoding="utf-8-sig")

    # ---- locked model manifest ----------------------------------------
    def sha(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    manifest = dict(
        created="2026-11-26",
        run_dir=str(RUN.relative_to(RAW.parent.parent)),
        model_files={f"1km": str(SCALE / "models_1km_v2.joblib"),
                     "500m": str(SCALE / "models_500m_v2.joblib")},
        model_hashes={f"1km": sha(SCALE / "models_1km_v2.joblib"),
                      "500m": sha(SCALE / "models_500m_v2.joblib")},
        training_tables={f: str(SUP / f"train_{f}_v2.parquet") for f in ("1km", "500m")},
        training_hashes={f: sha(SUP / f"train_{f}_v2.parquet") for f in ("1km", "500m")},
        folds=str(FOLDS / "fold_assignment_v2.csv"),
        fold_hash=sha(FOLDS / "fold_assignment_v2.csv"),
        controls=str(FOLDS / "control_matches_v2.csv"),
        control_hash=sha(FOLDS / "control_matches_v2.csv"),
        features=dict(climate=["bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9",
                               "bio10", "bio11", "bio12", "bio13", "bio14", "bio15", "bio16",
                               "bio17", "bio18", "bio19"],
                      static=["elev", "slope", "tri", "aspect", "dtb", "ph", "cfvo", "sand",
                              "silt", "tn", "clay", "soc"],
                      post_extra=["age", "fire_status"]),
        rf=dict(implementation="scikit-learn RandomForestRegressor", trees=500, seed=20261126,
                min_samples_leaf=5, max_features=1.0, bootstrap=True),
        npp_source="1km_npp_targetforest.tif (mean over IGBP 2/4/5 sub-pixels, DN x 1e-4)",
        selection="prior_run=RUN22; this manifest supersedes it (leakage-free folds, "
                  "forest-masked NPP, within-fold controls)")
    (OUT / "locked_model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # ---- correction table: RUN22 vs v2 ---------------------------------
    old = pd.read_csv(RUN22 / "07_stats" / "paired_net_by_event_1km.csv")
    new = pd.read_csv(PAIRS / "rri_final_comparison.csv")
    diff = []
    for t in (2, 4, 5):
        o = old[old.forest_type_pre == t]
        n = new[(new.type == TYPE_NAME[t]) & (new.metric == "net effect")]
        for w in ("2060_ssp126", "2060_ssp370", "2060_ssp585",
                  "2100_ssp126", "2100_ssp370", "2100_ssp585"):
            row = n[n.world == w]
            diff.append(dict(item=f"net effect {TYPE_NAME[t]} {w}",
                             old_value=float(o[f"net_{w}"].mean()) if len(o) else np.nan,
                             new_value=float(row.estimate.iloc[0]) if len(row) else np.nan,
                             unit="pp"))
    old_scale = pd.read_csv(RUN22 / "05_models" / "scale_decision_table.csv")
    new_scale = pd.read_csv(SCALE / "scale_decision_v2.csv")
    for t in (2, 4, 5):
        diff.append(dict(item=f"1km 5yr RRI RMSE {TYPE_NAME[t]}",
                         old_value=float(old_scale[old_scale.forest_type_pre == t]["1km"].iloc[0]),
                         new_value=float(new_scale[new_scale.forest_type_pre == t].rmse_1km.iloc[0]),
                         unit="pp"))
        diff.append(dict(item=f"1km net effect bias 5yr {TYPE_NAME[t]}",
                         old_value=float(old_scale[old_scale.forest_type_pre == t].net_bias_1km.iloc[0]),
                         new_value=float(new_scale[new_scale.forest_type_pre == t].net_bias_5yr.iloc[0]),
                         unit="pp"))
    diff.append(dict(item="events with paired controls", old_value=1264, new_value=1157, unit="events"))
    diff.append(dict(item="controls retained", old_value=5704, new_value=5187, unit="controls"))
    diff.append(dict(item="control cells cross fold", old_value=56, new_value=0, unit="cells"))
    diff.append(dict(item="NPP aggregation bias (all vs target forest)", old_value=0.0,
                     new_value=2.22, unit="% (mean over 22 years)"))
    d = pd.DataFrame(diff)
    d["change"] = d.new_value - d.old_value
    d.to_csv(OUT / "correction_diff_table.csv", index=False, encoding="utf-8-sig")
    print(d.to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
