"""P0.4 — re-run the seven climate runs on the corrected model and redo the paired
statistics with valid-pair masks and real spatial-block intervals.

Differences against RUN22:
  * models and sites come from the leakage-free, forest-masked v2 support
  * only events whose burned site AND at least one control are valid in all seven
    runs enter the paired estimates
  * baseline level, future levels, delta-versus-baseline, period contrast and the
    net effect each get their own interval, all from 1-degree block resampling
  * the unburned metric is named NPP relative-change index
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
SUP = RUN / "02_p0_support"
FOLDS = RUN / "01_p0_folds"
OUT = RUN / "04_p0_pairs"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN22 / "scripts"))
import run_scenarios as rs  # noqa: E402

rs.SCEN = OUT          # redirect the parquet output of run_scenarios helpers
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
WORLDS = rs.ENSEMBLE_RUNS
REPS = 2000
SEED = 20261126
NPP_SCALE = 0.0001


def build_sites() -> pd.DataFrame:
    ev = pd.read_csv(FOLDS / "fold_assignment_v2.csv")
    ctrl = pd.read_csv(FOLDS / "control_matches_v2.csv")
    burned = ev[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row", "cell_col",
                 "fold_id_v2", "block_group"]].copy()
    burned["fire_status"] = 1
    burned["site_id"] = burned.event_id
    burned["weight"] = 1.0
    controls = ctrl[["event_id", "cohort", "fire_year", "forest_type_pre", "cell_row", "cell_col",
                     "fold_id_v2", "block_group", "weight"]].copy()
    controls["fire_status"] = 0
    controls["site_id"] = (controls.cohort.astype(str) + "_c_" + controls.cell_row.astype(str) +
                           "_" + controls.cell_col.astype(str) + "_" + controls.index.astype(str))
    sites = pd.concat([burned, controls], ignore_index=True)
    sites = sites.rename(columns={"fold_id_v2": "fold_id"})
    return sites.reset_index(drop=True)


def main() -> int:
    import joblib
    sites = build_sites()
    print(f"sites {len(sites)} ({sites.fire_status.value_counts().to_dict()})", flush=True)
    models = joblib.load(RUN / "03_p0_scale" / "models_1km_v2.joblib")
    static = rs.read_static(sites)
    status = sites.fire_status.to_numpy()

    frames = []
    for world in WORLDS:
        climate = rs.read_climate(world, sites)
        pred = rs.predict_run(models, sites, climate, static, status)
        rri = rs.rri_table(pred)
        rri["site_id"] = sites.site_id.values
        rri["event_id"] = sites.event_id.values
        rri["fire_status"] = status
        rri["forest_type_pre"] = sites.forest_type_pre.values
        rri["fire_year"] = sites.fire_year.values
        rri["block_group"] = sites.block_group.values
        rri["weight"] = sites.weight.values
        rri["world"] = world
        frames.append(rri)
        print(f"  {world}: {len(rri)} sites", flush=True)
    rri = pd.concat(frames, ignore_index=True)
    rri.to_parquet(OUT / "site_rri_1km_v2.parquet", index=False)

    # ---- valid pairs: event must be finite in all seven runs, both arms ----
    wide = rri.pivot_table(index=["site_id", "event_id", "fire_status", "forest_type_pre",
                                  "block_group", "weight"], columns="world", values="rri5").reset_index()
    need = [c for c in WORLDS if c in wide.columns]
    wide["all_valid"] = np.isfinite(wide[need]).all(axis=1)
    burned = wide[(wide.fire_status == 1) & wide.all_valid].drop_duplicates("event_id")
    valid_events = set(burned.event_id)
    ctrl_ok = wide[(wide.fire_status == 0) & wide.all_valid & wide.event_id.isin(valid_events)]
    ctrl_events = set(ctrl_ok.event_id)
    valid_events &= ctrl_events
    print(f"paired-valid events: {len(valid_events)} of {wide.event_id.nunique()}", flush=True)

    site_valid = wide[wide.all_valid & wide.event_id.isin(valid_events)]
    site_valid = site_valid.rename(columns={"rri5": "unused"}) if "rri5" in site_valid.columns else site_valid

    # ---- event-level table with frozen control weights -------------------
    events = []
    for (eid, t, blk), g in site_valid.groupby(["event_id", "forest_type_pre", "block_group"]):
        b = g[g.fire_status == 1]
        c = g[g.fire_status == 0]
        if b.empty or c.empty:
            continue
        w = c.weight.to_numpy(float)
        w = w / w.sum()
        row = dict(event_id=eid, forest_type_pre=int(t), block_group=blk,
                   n_controls=int(len(c)))
        for world in need:
            row[f"burn_{world}"] = float(b[world].iloc[0])
            row[f"ctrl_{world}"] = float(np.average(c[world].to_numpy(float), weights=w))
        events.append(row)
    ev = pd.DataFrame(events)
    for world in need[1:]:
        ev[f"d_burn_{world}"] = ev[f"burn_{world}"] - ev["burn_baseline"]
        ev[f"d_ctrl_{world}"] = ev[f"ctrl_{world}"] - ev["ctrl_baseline"]
        ev[f"net_{world}"] = ev[f"d_burn_{world}"] - ev[f"d_ctrl_{world}"]
    ev.to_csv(OUT / "paired_events_v2.csv", index=False, encoding="utf-8-sig")

    # ---- estimates with block bootstrap --------------------------------
    def boot(values: np.ndarray, blocks: np.ndarray, reps: int = REPS) -> tuple[float, float]:
        rng = np.random.default_rng(SEED)
        uniq = np.unique(blocks)
        idx_by = {b: np.nonzero(blocks == b)[0] for b in uniq}
        means = []
        for _ in range(reps):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by[b] for b in pick])
            means.append(float(np.mean(values[idx])))
        return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

    rows = []
    for t in (2, 4, 5):
        sub = ev[ev.forest_type_pre == t]
        if sub.empty:
            continue
        blocks = sub.block_group.to_numpy()
        for world in need:
            for kind, col in (("burned RRI5", f"burn_{world}"),
                              ("unburned NPP index", f"ctrl_{world}")):
                lo, hi = boot(sub[col].to_numpy(), blocks)
                rows.append(dict(type=TYPE_NAME[t], metric=kind, world=world,
                                 estimate=float(sub[col].mean()), lo=lo, hi=hi,
                                 n_events=int(len(sub))))
            if world != "baseline":
                for kind, col in (("burned dRRI", f"d_burn_{world}"),
                                  ("unburned dNPP index", f"d_ctrl_{world}"),
                                  ("net effect", f"net_{world}")):
                    lo, hi = boot(sub[col].to_numpy(), blocks)
                    rows.append(dict(type=TYPE_NAME[t], metric=kind, world=world,
                                     estimate=float(sub[col].mean()), lo=lo, hi=hi,
                                     n_events=int(len(sub))))
    est = pd.DataFrame(rows)
    est.to_csv(OUT / "rri_final_comparison.csv", index=False, encoding="utf-8-sig")

    # ---- period contrast inside the same SSP ---------------------------
    pc = []
    for ssp in ("ssp126", "ssp370", "ssp585"):
        for t in (2, 4, 5):
            sub = ev[ev.forest_type_pre == t]
            if sub.empty:
                continue
            for metric, a, b in (("net effect", f"net_2060_{ssp}", f"net_2100_{ssp}"),
                                 ("burned dRRI", f"d_burn_2060_{ssp}", f"d_burn_2100_{ssp}")):
                diff = (sub[b] - sub[a]).to_numpy()
                lo, hi = boot(diff, sub.block_group.to_numpy())
                pc.append(dict(type=TYPE_NAME[t], ssp=ssp, metric=metric,
                               estimate=float(diff.mean()), lo=lo, hi=hi, n_events=int(len(sub))))
    pd.DataFrame(pc).to_csv(OUT / "period_contrast_v2.csv", index=False, encoding="utf-8-sig")

    # ---- sample accounting --------------------------------------------
    acct = []
    for t in (2, 4, 5):
        all_t = wide[(wide.forest_type_pre == t) & (wide.fire_status == 1)]
        ok_t = ev[ev.forest_type_pre == t]
        acct.append(dict(type=TYPE_NAME[t], all_burned_events=int(all_t.event_id.nunique()),
                         valid_pairs=int(len(ok_t)),
                         blocks=int(ok_t.block_group.nunique()),
                         fire_events_valid=int(len(ok_t.event_id.unique()))))
    pd.DataFrame(acct).to_csv(OUT / "valid_pairs_by_group.csv", index=False)

    print(est[est.metric == "net effect"].to_string(index=False), flush=True)
    print(pd.DataFrame(acct).to_string(index=False), flush=True)
    print(pd.DataFrame(pc).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
