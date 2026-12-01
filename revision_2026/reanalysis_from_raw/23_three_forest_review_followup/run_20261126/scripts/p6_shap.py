"""P6 — RF-SHAP (and XGBoost-SHAP) attribution of the modelled RRI, following the
manuscript's method: fit a meta-model of recovery on the environmental predictors,
then use Shapley values for global and per-forest-type attribution.

Target: RRI5 (five-year mean) and RRImax (best year within five years) predicted by
the locked two-model chain on a stratified random sample of the burned-forest map
support.  Predictors: 18 CHELSA variables + 12 static variables (same set as the
chain), so the meta-model describes how the chain maps climate to recovery.
"""
from __future__ import annotations

import json
import sys
import time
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
MAPS = RUN / "05_p0_maps"
SCALE = RUN / "03_p0_scale"
OUT = RUN / "12_shap"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN22 / "scripts"))
import run_scenarios as rs  # noqa: E402

BIOS = rs.BIOS
STATIC = rs.STATIC
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
RUNS = ["baseline", "2060_ssp126", "2060_ssp370", "2060_ssp585",
        "2100_ssp126", "2100_ssp370", "2100_ssp585"]
N_CELLS_PER_TYPE = 3000
SHAP_SAMPLE = 1000
SEED = 20261126


def build_targets() -> pd.DataFrame:
    import joblib
    cells = pd.read_parquet(MAPS / "map_cells_main.parquet")
    parts = []
    for t in (2, 4, 5):
        sub = cells[cells.forest_type_pre == t]
        n = min(len(sub), N_CELLS_PER_TYPE)
        parts.append(sub.sample(n, random_state=SEED))
    cells = pd.concat(parts, ignore_index=True)
    print(f"sampled map cells: {len(cells)}", flush=True)
    models = joblib.load(SCALE / "models_1km_v2.joblib")
    static = rs.read_static(cells)
    status = np.ones(len(cells), dtype=int)
    frames = []
    for w in RUNS:
        clim = rs.read_climate(w, cells)
        pred = rs.predict_run(models, cells, clim, static, status)
        rri = rs.rri_table(pred)
        df = pd.DataFrame(dict(cell_row=cells.cell_row.values, cell_col=cells.cell_col.values,
                               forest_type_pre=cells.forest_type_pre.values,
                               world=w, rri5=rri.rri5.values,
                               rrimax=rri[[f"rri_y{k}" for k in range(1, 6)]].max(axis=1).values))
        for b in BIOS:
            df[b] = clim[b].values
        for s in STATIC:
            df[s] = static[s].values
        frames.append(df)
        print(f"  {w}: {len(df)} cells", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(OUT / "shap_targets.parquet", index=False)
    return out


def fit_shap(dt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    import shap
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import cross_val_score

    feats = BIOS + STATIC
    rows, swarms, depend = [], [], []
    for world in RUNS:
        for t in (2, 4, 5):
            sub = dt[(dt.world == world) & (dt.forest_type_pre == t)]
            if len(sub) < 300:
                continue
            X = sub[feats].to_numpy(np.float32)
            for target in ("rri5", "rrimax"):
                y = sub[target].to_numpy(np.float64)
                t0 = time.time()
                rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                           max_features=1.0, random_state=SEED, n_jobs=-1,
                                           oob_score=True, bootstrap=True)
                rf.fit(X, y)
                r2 = float(rf.oob_score_)
                idx = np.random.default_rng(SEED).choice(len(X), min(SHAP_SAMPLE, len(X)),
                                                         replace=False)
                explainer = shap.TreeExplainer(rf)
                sv = explainer.shap_values(X[idx])
                imp = np.abs(sv).mean(axis=0)
                for f, v in zip(feats, imp):
                    rows.append(dict(world=world, type=TYPE_NAME[t], target=target,
                                     variable=f, mean_abs_shap=float(v)))
                # store a compact swarm sample for the top variables later
                top = np.argsort(imp)[::-1][:10]
                for j in top:
                    for i in range(len(idx)):
                        swarms.append(dict(world=world, type=TYPE_NAME[t], target=target,
                                           variable=feats[j], value=float(X[idx[i], j]),
                                           shap=float(sv[i, j])))
                    depend.append(dict(world=world, type=TYPE_NAME[t], target=target,
                                       variable=feats[j]))
                print(f"  {world} {TYPE_NAME[t]} {target}: R2={r2:.3f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
                rows[-1]["r2"] = r2
    imp = pd.DataFrame(rows).merge(pd.DataFrame(rows).groupby(
        ["world", "type", "target"]).r2.first().rename("model_r2").reset_index(),
        on=["world", "type", "target"], how="left")
    imp.to_csv(OUT / "shap_importance_rf.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(swarms).to_csv(OUT / "shap_swarm_sample.csv", index=False, encoding="utf-8-sig")
    return imp, pd.DataFrame(swarms), pd.DataFrame(depend)


def xgb_compare(dt: pd.DataFrame, rf_imp: pd.DataFrame) -> pd.DataFrame:
    import shap
    import xgboost as xgb
    from sklearn.model_selection import cross_val_score
    feats = BIOS + STATIC
    rows = []
    for world in RUNS:
        for t in (2, 4, 5):
            sub = dt[(dt.world == world) & (dt.forest_type_pre == t)]
            if len(sub) < 300:
                continue
            X = sub[feats].to_numpy(np.float32)
            y = sub["rri5"].to_numpy(np.float64)
            model = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8,
                                     random_state=SEED, n_jobs=-1)
            model.fit(X, y)
            r2 = float(cross_val_score(model, X, y, cv=3, scoring="r2").mean())
            idx = np.random.default_rng(SEED).choice(len(X), min(SHAP_SAMPLE, len(X)), replace=False)
            sv = shap.TreeExplainer(model).shap_values(X[idx])
            imp = np.abs(sv).mean(axis=0)
            for f, v in zip(feats, imp):
                rows.append(dict(world=world, type=TYPE_NAME[t], target="rri5",
                                 variable=f, mean_abs_shap=float(v), model_r2=r2))
            print(f"  XGB {world} {TYPE_NAME[t]}: R2={r2:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "shap_importance_xgb.csv", index=False, encoding="utf-8-sig")
    # rank agreement with RF
    agree = []
    for (w, t), g in out.groupby(["world", "type"]):
        r = rf_imp[(rf_imp.world == w) & (rf_imp.type == t) & (rf_imp.target == "rri5")]
        m = g.merge(r, on="variable", suffixes=("_xgb", "_rf"))
        if len(m) > 5:
            rho = m.mean_abs_shap_xgb.rank().corr(m.mean_abs_shap_rf.rank(), method="spearman")
            agree.append(dict(world=w, type=t, spearman=float(rho), n=len(m)))
    pd.DataFrame(agree).to_csv(OUT / "shap_rf_xgb_agreement.csv", index=False, encoding="utf-8-sig")
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="targets,rf,xgb")
    args = ap.parse_args()
    st = set(args.stages.split(","))
    tgt_path = OUT / "shap_targets.parquet"
    if "targets" in st or not tgt_path.exists():
        dt = build_targets()
    else:
        dt = pd.read_parquet(tgt_path)
    if "rf" in st:
        rf_imp, swarm, dep = fit_shap(dt)
        print(rf_imp.groupby(["target"]).model_r2.mean().round(3).to_string(), flush=True)
    if "xgb" in st:
        rf_imp = pd.read_csv(OUT / "shap_importance_rf.csv")
        xgb_compare(dt, rf_imp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
