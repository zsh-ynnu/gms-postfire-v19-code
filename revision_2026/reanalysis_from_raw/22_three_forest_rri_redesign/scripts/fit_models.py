"""Fit the two linked random forests on both scales and run spatial block CV.

Model 1 (pre-fire): NPP(Y-1) from climate + static variables only.
Model 2 (post-fire): annual NPP for ages 1..5 from climate + static + age + fire status.

Both use 500 trees, seed 20261126, min_samples_leaf 5, max_features 1.0 and the
event-level weights stored in the training table.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = gk.RUN
TRAIN = RUN / "04_train"
MODELS = RUN / "05_models"
BIOS = ["bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9", "bio10",
        "bio11", "bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18", "bio19"]
STATIC = ["elev", "slope", "tri", "aspect", "dtb", "ph", "cfvo", "sand", "silt", "tn", "clay", "soc"]
SEED = 20261126
TREES = 500


def read_table(stem: str) -> pd.DataFrame:
    pq = TRAIN / f"{stem}.parquet"
    if pq.exists():
        try:
            return pd.read_parquet(pq)
        except Exception:  # noqa: BLE001
            pass
    return pd.read_csv(TRAIN / f"{stem}.csv")


def metrics(obs: np.ndarray, pred: np.ndarray, w: np.ndarray | None = None) -> dict:
    ok = np.isfinite(obs) & np.isfinite(pred)
    if not ok.any():
        return dict(n=0, bias=np.nan, mae=np.nan, rmse=np.nan, r2=np.nan)
    o, p = obs[ok], pred[ok]
    ww = np.ones(ok.sum()) if w is None else w[ok]
    resid = p - o
    mean_o = np.average(o, weights=ww)
    return dict(n=int(ok.sum()), bias=float(np.average(resid, weights=ww)),
                mae=float(np.average(np.abs(resid), weights=ww)),
                rmse=float(np.sqrt(np.average(resid ** 2, weights=ww))),
                r2=float(1 - np.average(resid ** 2, weights=ww) /
                         np.average((o - mean_o) ** 2, weights=ww)))


def make_model(type_variant: bool = False):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(
        n_estimators=TREES, min_samples_leaf=5, max_features=1.0,
        random_state=SEED, n_jobs=-1, bootstrap=True)


def fit_scale(dt: pd.DataFrame, label: str, type_variant: bool = False) -> dict:
    from sklearn.ensemble import RandomForestRegressor  # noqa: F401
    t0 = time.time()
    pre = dt[dt.offset == -1].reset_index(drop=True)
    post = dt[dt.offset != -1].reset_index(drop=True)
    post["age"] = post["offset"].astype(float)

    feats_pre = BIOS + STATIC + (["type_2", "type_4", "type_5"] if type_variant else [])
    feats_post = BIOS + STATIC + ["age", "fire_status"] + (["type_2", "type_4", "type_5"] if type_variant else [])
    for name, t in (("type_2", 2), ("type_4", 4), ("type_5", 5)):
        for frame in (pre, post):
            frame[name] = (frame["forest_type_pre"] == t).astype(np.int8)

    print(f"[{label}{'-type' if type_variant else ''}] pre rows {len(pre)}, post rows {len(post)}", flush=True)
    Xpre = pre[feats_pre].to_numpy(dtype=np.float32)
    ypre = pre["observed_npp"].to_numpy(dtype=np.float64)
    wpre = pre["sample_weight"].to_numpy(dtype=np.float64)
    Xpost = post[feats_post].to_numpy(dtype=np.float32)
    ypost = post["observed_npp"].to_numpy(dtype=np.float64)
    wpost = post["sample_weight"].to_numpy(dtype=np.float64)

    m_pre = make_model()
    m_pre.fit(Xpre, ypre, sample_weight=wpre)
    m_post = make_model()
    m_post.fit(Xpost, ypost, sample_weight=wpost)
    print(f"[{label}] full fit in {time.time()-t0:.0f}s", flush=True)

    # ---- spatial block cross-validation --------------------------------
    folds = sorted(pre["fold_id"].dropna().unique())
    hold = []
    for fd in folds:
        tr_pre = pre[pre.fold_id != fd]
        te_pre = pre[pre.fold_id == fd]
        tr_post = post[post.fold_id != fd]
        te_post = post[post.fold_id == fd]
        if len(te_pre) < 20 or len(te_post) < 20:
            continue
        m1 = make_model()
        m1.fit(tr_pre[feats_pre].to_numpy(np.float32), tr_pre["observed_npp"].to_numpy(),
               sample_weight=tr_pre["sample_weight"].to_numpy())
        m2 = make_model()
        m2.fit(tr_post[feats_post].to_numpy(np.float32), tr_post["observed_npp"].to_numpy(),
               sample_weight=tr_post["sample_weight"].to_numpy())
        p1 = m1.predict(te_pre[feats_pre].to_numpy(np.float32))
        p2 = m2.predict(te_post[feats_post].to_numpy(np.float32))
        pre_hat = pd.DataFrame(dict(site_id=te_pre.site_id, pair_id=te_pre.pair_id,
                                    fire_status=te_pre.fire_status,
                                    forest_type_pre=te_pre.forest_type_pre,
                                    Y=te_pre.Y, npp_pre_hat=p1,
                                    npp_pre_obs=te_pre.observed_npp.values))
        post_hat = pd.DataFrame(dict(site_id=te_post.site_id, pair_id=te_post.pair_id,
                                     fire_status=te_post.fire_status,
                                     forest_type_pre=te_post.forest_type_pre,
                                     Y=te_post.Y, offset=te_post.offset,
                                     npp_hat=p2, npp_obs=te_post.observed_npp.values))
        merged = post_hat.merge(pre_hat, on=["site_id", "pair_id", "fire_status",
                                             "forest_type_pre", "Y"])
        merged["fold"] = fd
        hold.append(merged)
    cv = pd.concat(hold, ignore_index=True)
    cv["rri_hat"] = 100 * cv.npp_hat / cv.npp_pre_hat
    cv["rri_obs"] = 100 * cv.npp_obs / cv.npp_pre_obs
    agg = cv.groupby("site_id").agg(rri5_hat=("rri_hat", "mean"),
                                    rri5_obs=("rri_obs", "mean"),
                                    forest_type_pre=("forest_type_pre", "first"),
                                    fire_status=("fire_status", "first"),
                                    pair_id=("pair_id", "first"),
                                    fold=("fold", "first")).reset_index()

    by_type = []
    for t, g in agg.groupby("forest_type_pre"):
        m = metrics(g.rri5_obs.values, g.rri5_hat.values)
        by_type.append(dict(scale=label, forest_type_pre=int(t), **m))
    by_type = pd.DataFrame(by_type)

    stage = []
    for (t, off), g in cv.groupby(["forest_type_pre", "offset"]):
        m = metrics(g.rri_obs.values, g.rri_hat.values)
        stage.append(dict(scale=label, forest_type_pre=int(t), offset=int(off), **m))
    stage = pd.DataFrame(stage)

    # burned minus unburned five-year RRI, per paired event
    net = agg.groupby(["pair_id", "forest_type_pre", "fire_status"]).agg(
        rri5_hat=("rri5_hat", "mean"), rri5_obs=("rri5_obs", "mean")).reset_index()
    net = net.pivot_table(index=["pair_id", "forest_type_pre"], columns="fire_status",
                          values=["rri5_hat", "rri5_obs"]).reset_index()
    net.columns = ["pair_id", "forest_type_pre", "rri5_hat_0", "rri5_hat_1",
                   "rri5_obs_0", "rri5_obs_1"]
    net["net_hat"] = net.rri5_hat_1 - net.rri5_hat_0
    net["net_obs"] = net.rri5_obs_1 - net.rri5_obs_0
    net_summary = []
    for t, g in net.groupby("forest_type_pre"):
        m = metrics(g.net_obs.values, g.net_hat.values)
        net_summary.append(dict(scale=label, forest_type_pre=int(t),
                                **{f"net_{k}": v for k, v in m.items()}))
    net_summary = pd.DataFrame(net_summary)

    return dict(models=dict(pre=m_pre, post=m_post, feats_pre=feats_pre, feats_post=feats_post),
                cv=cv, agg=agg, by_type=by_type, stage=stage, net=net_summary,
                fold_net=net, label=label + ("_type" if type_variant else ""))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default="train_chelsa1km:1km,train_native500:500m")
    ap.add_argument("--type-variant", action="store_true", default=True)
    args = ap.parse_args()
    pairs = [tuple(x.split(":")) for x in args.stems.split(",")]
    MODELS.mkdir(parents=True, exist_ok=True)
    import joblib
    results = {}
    for stem, label in pairs:
        dt = read_table(stem)
        res = fit_scale(dt, label)
        joblib.dump(res["models"], MODELS / f"models_{label}.joblib")
        res["by_type"].to_csv(MODELS / f"validation_rri5_by_type_{label}.csv", index=False)
        res["stage"].to_csv(MODELS / f"validation_rri_by_stage_{label}.csv", index=False)
        res["net"].to_csv(MODELS / f"validation_net_by_type_{label}.csv", index=False)
        res["fold_net"].to_csv(MODELS / f"validation_net_by_event_{label}.csv", index=False)
        res["agg"].to_csv(MODELS / f"holdout_rri5_{label}.csv", index=False)
        results[label] = res
        print(res["by_type"].to_string(), flush=True)
        print(res["net"].to_string(), flush=True)

    if len(pairs) == 1:
        print("single-scale run; scale comparison skipped", flush=True)
        return 0
    cmp = pd.concat([results["1km"]["by_type"], results["500m"]["by_type"]], ignore_index=True)
    pivot = cmp.pivot_table(index="forest_type_pre", columns="scale", values="rmse")
    pivot["rmse_increase_1km"] = pivot["1km"] / pivot["500m"] - 1
    net_p = pd.concat([results["1km"]["net"], results["500m"]["net"]], ignore_index=True)
    net_p = net_p.pivot_table(index="forest_type_pre", columns="scale", values="net_bias")
    gap = results["1km"]["fold_net"].groupby("forest_type_pre").net_obs.mean().rename("observed_gap")
    dec = pivot.join(net_p.rename(columns={"1km": "net_bias_1km"})[["net_bias_1km"]])
    dec = dec.join(gap)
    dec["bias_limit"] = np.maximum(0.5, 0.20 * dec["observed_gap"].abs())
    dec["pass_1km"] = (dec["rmse_increase_1km"] <= 0.10) & (dec["net_bias_1km"].abs() <= dec["bias_limit"])
    dec.reset_index().to_csv(MODELS / "scale_decision_table.csv", index=False)
    print("\nSCALE DECISION\n", dec.to_string(), flush=True)

    # forest-type variant on the 1 km scale (pre-registered comparison)
    dt1 = read_table("train_chelsa1km")
    var = fit_scale(dt1, "1km", type_variant=True)
    joblib.dump(var["models"], MODELS / "models_1km_type.joblib")
    var["by_type"].to_csv(MODELS / "validation_rri5_by_type_1km_type.csv", index=False)
    var["net"].to_csv(MODELS / "validation_net_by_type_1km_type.csv", index=False)
    crit = results["1km"]["by_type"].merge(var["by_type"], on="forest_type_pre", suffixes=("_main", "_type"))
    crit["rmse_change"] = crit["rmse_type"] / crit["rmse_main"] - 1
    crit.to_csv(MODELS / "forest_type_variant_comparison.csv", index=False)
    print("\nTYPE VARIANT\n", crit.to_string(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
