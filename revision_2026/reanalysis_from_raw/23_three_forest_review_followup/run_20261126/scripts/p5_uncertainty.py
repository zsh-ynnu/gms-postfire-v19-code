"""P5 (pilot) — refit uncertainty and GCM sign agreement with the locked v2 chain.

1. Refit the two linked models five times with different seeds, predict the seven
   climate runs on the fixed paired sites, rebuild RRI from the refitted numerator
   and denominator, and report the spread of the net effect per type and run.
2. Run the 30 single-GCM climates through the same locked chain and count how many
   GCMs agree in sign for each type / run / period contrast.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
RUN22 = RAW / "22_three_forest_rri_redesign"
SUP = RUN / "02_p0_support"
FOLDS = RUN / "01_p0_folds"
OUT = RUN / "10_p5_uncertainty"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN22 / "scripts"))
import fit_models as fm  # noqa: E402
import run_scenarios as rs  # noqa: E402

TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
WORLDS = rs.ENSEMBLE_RUNS
GCMS = ["GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL"]
SSPS = ["ssp126", "ssp370", "ssp585"]
N_REFITS = 30
BASE_SEED = 20261126


def build_sites() -> pd.DataFrame:
    ev = pd.read_csv(FOLDS / "fold_assignment_v2.csv")
    ctrl = pd.read_csv(FOLDS / "control_matches_v2.csv")
    burned = ev[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row", "cell_col"]].copy()
    burned["fire_status"] = 1
    burned["site_id"] = burned.event_id
    burned["weight"] = 1.0
    controls = ctrl[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row",
                     "cell_col", "weight"]].copy()
    controls["fire_status"] = 0
    controls["site_id"] = (controls.cohort.astype(str) + "_c_" + controls.cell_row.astype(str) +
                           "_" + controls.cell_col.astype(str) + "_" + controls.index.astype(str))
    return pd.concat([burned, controls], ignore_index=True).reset_index(drop=True)


def fit_chain(dt: pd.DataFrame, seed: int):
    pre = dt[dt.offset == -1].reset_index(drop=True)
    post = dt[dt.offset != -1].reset_index(drop=True).copy()
    post["age"] = post["offset"].astype(float)
    f_pre = fm.BIOS + fm.STATIC
    f_post = fm.BIOS + fm.STATIC + ["age", "fire_status"]
    m1 = fm.make_model()
    m1.set_params(random_state=seed)
    m1.fit(pre[f_pre].to_numpy(np.float32), pre.observed_npp.to_numpy(),
           sample_weight=pre.sample_weight.to_numpy())
    m2 = fm.make_model()
    m2.set_params(random_state=seed)
    m2.fit(post[f_post].to_numpy(np.float32), post.observed_npp.to_numpy(),
           sample_weight=post.sample_weight.to_numpy())
    return dict(pre=m1, post=m2, feats_pre=f_pre, feats_post=f_post)


def net_effects(rri: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    rri = rri.copy()
    rri["event_id"] = sites.event_id.values
    rri["forest_type_pre"] = sites.forest_type_pre.values
    rri["fire_status"] = sites.fire_status.values
    rri["weight"] = sites.weight.values
    agg = rri.groupby(["event_id", "fire_status"]).apply(
        lambda g: np.average(g.rri5, weights=g.weight), include_groups=False).unstack()
    if 0 not in agg.columns or 1 not in agg.columns:
        return pd.DataFrame()
    net = (agg[1] - agg[0]).dropna().rename("net")
    meta = sites.drop_duplicates("event_id").set_index("event_id").forest_type_pre
    out = net.reset_index().rename(columns={"index": "event_id"})
    out["forest_type_pre"] = out.event_id.map(meta)
    return out


def refit_stage() -> int:
    dt = pd.read_parquet(SUP / "train_1km_v2.parquet")
    sites = build_sites()
    static = rs.read_static(sites)
    status = sites.fire_status.to_numpy()
    climates = {w: rs.read_climate(w, sites) for w in WORLDS}
    rows = []
    for i in range(N_REFITS):
        seed = BASE_SEED + i
        models = fit_chain(dt, seed)
        print(f"refit {i+1}/{N_REFITS} seed {seed}", flush=True)
        for w in WORLDS:
            pred = rs.predict_run(models, sites, climates[w], static, status)
            rri = rs.rri_table(pred)
            net = net_effects(rri, sites)
            base_rri = None
            for t in (2, 4, 5):
                for kind, frame in (("burned_rri5", rri.assign(ft=sites.forest_type_pre.values,
                                                               fs=status)),):
                    sub = frame[(frame.ft == t) & (frame.fs == 1)]
                    rows.append(dict(refit=i + 1, seed=seed, world=w, type=TYPE_NAME[t],
                                     metric="burned_rri5", value=float(sub.rri5.mean())))
                if len(net):
                    nt = net[net.forest_type_pre == t]
                    rows.append(dict(refit=i + 1, seed=seed, world=w, type=TYPE_NAME[t],
                                     metric="net_effect", value=float(nt.net.mean())))
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "refit_raw_values.csv", index=False, encoding="utf-8-sig")

    summ = (raw.groupby(["world", "type", "metric"]).value
            .agg(mean="mean", sd="std", lo="min", hi="max").reset_index())
    # deltas relative to baseline and period contrasts, per refit
    piv = raw.pivot_table(index=["refit", "type", "metric"], columns="world", values="value").reset_index()
    d_rows = []
    for _, r in piv.iterrows():
        for w in WORLDS[1:]:
            d_rows.append(dict(refit=r.refit, type=r["type"], metric=r.metric, world=w,
                               delta=float(r[w] - r["baseline"])))
    d = pd.DataFrame(d_rows)
    dsum = (d.groupby(["type", "metric", "world"]).delta
            .agg(mean="mean", sd="std", lo="min", hi="max").reset_index())
    dsum.to_csv(OUT / "refit_effect_intervals.csv", index=False, encoding="utf-8-sig")
    summ.to_csv(OUT / "refit_level_intervals.csv", index=False, encoding="utf-8-sig")
    print(dsum[dsum.metric == "net_effect"].to_string(index=False), flush=True)

    # period contrast within the same SSP, per refit
    pc = []
    for _, r in piv.iterrows():
        for ssp in SSPS:
            pc.append(dict(refit=r.refit, type=r["type"], metric=r.metric, ssp=ssp,
                           contrast=float(r[f"2100_{ssp}"] - r[f"2060_{ssp}"])))
    pcd = (pd.DataFrame(pc).groupby(["type", "metric", "ssp"]).contrast
           .agg(mean="mean", sd="std", lo="min", hi="max", n_positive=lambda s: int((s > 0).sum()))
           .reset_index())
    pcd.to_csv(OUT / "ssp_and_period_contrasts.csv", index=False, encoding="utf-8-sig")
    print(pcd[pcd.metric == "net_effect"].to_string(index=False), flush=True)
    return 0


def gcm_stage() -> int:
    import joblib
    models = joblib.load(RUN / "03_p0_scale" / "models_1km_v2.joblib")
    sites = build_sites()
    static = rs.read_static(sites)
    status = sites.fire_status.to_numpy()
    base = rs.read_climate("baseline", sites)
    base_pred = rs.predict_run(models, sites, base, static, status)
    base_rri = rs.rri_table(base_pred)
    net_base = net_effects(base_rri, sites)

    rows = []
    for tag in ("2060", "2100"):
        for ssp in SSPS:
            for gcm in GCMS:
                world = f"{tag}_{gcm}__{ssp}"
                clim = rs.read_climate(world, sites)
                pred = rs.predict_run(models, sites, clim, static, status)
                rri = rs.rri_table(pred)
                net = net_effects(rri, sites)
                rr = rri.assign(ft=sites.forest_type_pre.values, fs=status)
                for t in (2, 4, 5):
                    sub = rr[(rr.ft == t) & (rr.fs == 1)]
                    nb = net_base[net_base.forest_type_pre == t].net.mean()
                    nt = net[net.forest_type_pre == t].net.mean() if len(net) else np.nan
                    rows.append(dict(period=tag, ssp=ssp, gcm=gcm, type=TYPE_NAME[t],
                                     burned_delta=float(sub.rri5.mean() - 0.0),
                                     net_effect=float(nt),
                                     net_change=float(nt - nb) if np.isfinite(nt) and np.isfinite(nb) else np.nan))
                print(f"  {world} ok", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "gcm_raw_v2.csv", index=False, encoding="utf-8-sig")
    agg = (raw.groupby(["period", "ssp", "type"]).net_change
           .agg(n="size", n_pos=lambda s: int((s > 0).sum()), n_neg=lambda s: int((s < 0).sum()),
                median="median", lo="min", hi="max").reset_index())
    agg["sign_agreement"] = agg[["n_pos", "n_neg"]].max(axis=1) / agg.n
    agg.to_csv(OUT / "gcm_sign_agreement.csv", index=False, encoding="utf-8-sig")
    print(agg.to_string(index=False), flush=True)
    return 0


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="refit,gcm")
    args = ap.parse_args()
    st = set(args.stages.split(","))
    if "refit" in st:
        refit_stage()
    if "gcm" in st:
        gcm_stage()
    return 0


if __name__ == "__main__":
    sys.exit(main())
