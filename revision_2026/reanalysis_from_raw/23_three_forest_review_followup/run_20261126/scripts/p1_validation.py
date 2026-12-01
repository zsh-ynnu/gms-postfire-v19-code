"""P1 — leave-one-fire-year-out validation, simple benchmarks and multi-year
denominator sensitivity, all on the leakage-free v2 support.

Outputs
  p1_leave_year_metrics.csv      leave-one-fire-year-out RRI metrics by type
  p1_benchmark_comparison.csv    model vs fold-mean and branch-trajectory baselines
  p1_denominator_crri.csv        Y-1 vs Y-2 vs two-year denominator, CRRI and net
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
OUT = RUN / "06_p1_validation"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN22 / "scripts"))
import fit_models as fm  # noqa: E402

TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
BIOS = fm.BIOS
STATIC = fm.STATIC
OFFSETS = [-1, 1, 2, 3, 4, 5]


def metrics(obs, pred, w=None):
    ok = np.isfinite(obs) & np.isfinite(pred)
    if not ok.any():
        return dict(n=0, bias=np.nan, mae=np.nan, rmse=np.nan, r2=np.nan)
    o, p = obs[ok], pred[ok]
    ww = np.ones(ok.sum()) if w is None else w[ok]
    r = p - o
    mo = np.average(o, weights=ww)
    return dict(n=int(ok.sum()), bias=float(np.average(r, weights=ww)),
                mae=float(np.average(np.abs(r), weights=ww)),
                rmse=float(np.sqrt(np.average(r ** 2, weights=ww))),
                r2=float(1 - np.average(r ** 2, weights=ww) /
                         np.average((o - mo) ** 2, weights=ww)))


def fit_pair(dt: pd.DataFrame):
    pre = dt[dt.offset == -1].reset_index(drop=True)
    post = dt[dt.offset != -1].reset_index(drop=True).copy()
    post["age"] = post["offset"].astype(float)
    f_pre = BIOS + STATIC
    f_post = BIOS + STATIC + ["age", "fire_status"]
    m1 = fm.make_model()
    m1.fit(pre[f_pre].to_numpy(np.float32), pre.observed_npp.to_numpy(),
           sample_weight=pre.sample_weight.to_numpy())
    m2 = fm.make_model()
    m2.fit(post[f_post].to_numpy(np.float32), post.observed_npp.to_numpy(),
           sample_weight=post.sample_weight.to_numpy())
    return m1, m2, f_pre, f_post


def rri_from_predictions(pre_hat, post_hat, pre_obs, post_obs):
    return 100 * post_hat / pre_hat, 100 * post_obs / pre_obs


def leave_year_stage(dt: pd.DataFrame) -> pd.DataFrame:
    early = dt[dt.cohort == "2003_2007"].copy()
    years = sorted(early.fire_year.unique())
    rows = []
    for y in years:
        tr = dt[dt.fire_year != y]
        te = early[early.fire_year == y]
        if len(te) < 20:
            continue
        m1, m2, f_pre, f_post = fit_pair(tr)
        pre = te[te.offset == -1]
        post = te[te.offset != -1].copy()
        post["age"] = post["offset"].astype(float)
        p1 = m1.predict(pre[f_pre].to_numpy(np.float32))
        p2 = m2.predict(post[f_post].to_numpy(np.float32))
        pre_map = pd.Series(p1, index=pre.site_id).groupby(level=0).first()
        pre_obs = pd.Series(pre.observed_npp.to_numpy(), index=pre.site_id).groupby(level=0).first()
        post = post.assign(pred=p2)
        post["pre_hat"] = post.site_id.map(pre_map)
        post["pre_obs"] = post.site_id.map(pre_obs)
        post["rri_hat"] = 100 * post.pred / post.pre_hat
        post["rri_obs"] = 100 * post.observed_npp / post.pre_obs
        agg = post.groupby(["site_id", "forest_type_pre", "fire_status"]).agg(
            rri5_hat=("rri_hat", "mean"), rri5_obs=("rri_obs", "mean")).reset_index()
        for t in (2, 4, 5):
            for status in (1, 0):
                g = agg[(agg.forest_type_pre == t) & (agg.fire_status == status)]
                if g.empty:
                    continue
                m = metrics(g.rri5_obs.to_numpy(), g.rri5_hat.to_numpy())
                rows.append(dict(held_out_year=int(y), type=TYPE_NAME[t],
                                 status="burned" if status == 1 else "unburned", **m))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "p1_leave_year_metrics.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False), flush=True)
    return out


def benchmark_stage(dt: pd.DataFrame) -> pd.DataFrame:
    """Model versus two simple baselines on the same v2 spatial folds."""
    rows = []
    for fold in sorted(dt.fold_id.dropna().unique()):
        tr = dt[dt.fold_id != fold]
        te = dt[dt.fold_id == fold]
        m1, m2, f_pre, f_post = fit_pair(tr)
        pre = te[te.offset == -1]
        post = te[te.offset != -1].copy()
        post["age"] = post["offset"].astype(float)
        p1 = m1.predict(pre[f_pre].to_numpy(np.float32))
        p2 = m2.predict(post[f_post].to_numpy(np.float32))
        pre_map = pd.Series(p1, index=pre.site_id).groupby(level=0).first()
        pre_obs = pd.Series(pre.observed_npp.to_numpy(), index=pre.site_id).groupby(level=0).first()
        # baselines
        fold_pre_mean = float(tr[tr.offset == -1].observed_npp.mean())
        branch = tr[tr.offset != -1].groupby(["forest_type_pre", "fire_status", "offset"]).observed_npp.mean()
        post = post.assign(pred=p2)
        post["pre_hat"] = post.site_id.map(pre_map)
        post["pre_obs"] = post.site_id.map(pre_obs)
        post["rri_hat"] = 100 * post.pred / post.pre_hat
        post["rri_obs"] = 100 * post.observed_npp / post.pre_obs
        # baseline 1: constant pre-fire NPP (fold mean) and branch-mean post NPP
        post["base_pre"] = fold_pre_mean
        post["base_post"] = [branch.get((t, s, o), np.nan) for t, s, o in
                             zip(post.forest_type_pre, post.fire_status, post.offset)]
        post["rri_base"] = 100 * post.base_post / post.base_pre
        agg = post.groupby(["site_id", "forest_type_pre"]).agg(
            rri5_hat=("rri_hat", "mean"), rri5_obs=("rri_obs", "mean"),
            rri5_base=("rri_base", "mean")).reset_index()
        for t in (2, 4, 5):
            g = agg[agg.forest_type_pre == t]
            if g.empty:
                continue
            mm = metrics(g.rri5_obs.to_numpy(), g.rri5_hat.to_numpy())
            mb = metrics(g.rri5_obs.to_numpy(), g.rri5_base.to_numpy())
            rows.append(dict(fold=int(fold), type=TYPE_NAME[t],
                             model_rmse=mm["rmse"], model_bias=mm["bias"], model_r2=mm["r2"],
                             baseline_rmse=mb["rmse"], baseline_bias=mb["bias"], baseline_r2=mb["r2"],
                             n=mm["n"]))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "p1_benchmark_comparison.csv", index=False, encoding="utf-8-sig")
    summary = out.groupby("type").agg(model_rmse=("model_rmse", "mean"),
                                      baseline_rmse=("baseline_rmse", "mean"),
                                      model_r2=("model_r2", "mean"),
                                      baseline_r2=("baseline_r2", "mean")).reset_index()
    summary["rmse_gain_pct"] = 100 * (1 - summary.model_rmse / summary.baseline_rmse)
    print(summary.to_string(index=False), flush=True)
    return out


def denominator_stage(dt: pd.DataFrame) -> pd.DataFrame:
    """Observed CRRI with Y-1, Y-2 and the two-year mean as denominator."""
    import rasterio
    obs = dt.pivot_table(index=["site_id", "pair_id", "event_id", "fire_status",
                                "forest_type_pre", "fire_year", "Y", "fold_id", "cell_row", "cell_col"],
                         columns="offset", values="observed_npp").reset_index()
    # Y-2 and Y-3 are not part of the long table: read them from the masked stack
    years = list(range(2001, 2023))
    with rasterio.open(SUP / "1km_npp_targetforest.tif") as ds:
        stack = ds.read()
    def value_at(row, year):
        if year not in years:
            return np.nan
        v = float(stack[years.index(year), int(row.cell_row), int(row.cell_col)]) * 0.0001
        return v if v > 0 else np.nan
    obs["pre2"] = [value_at(r, int(r.Y) - 2) for r in obs.itertuples()]
    obs["pre3"] = [value_at(r, int(r.Y) - 3) for r in obs.itertuples()]
    rows = []
    ok = obs[[c for c in [-1, 1, 2, 3, 4, 5] if c in obs.columns]].notna().all(axis=1)
    two = obs["pre2"]
    has_two = two.notna()
    for t in (2, 4, 5):
        sub = obs[ok & (obs.forest_type_pre == t)]
        if sub.empty:
            continue
        post = sub[[1, 2, 3, 4, 5]].mean(axis=1)
        for label, denom in (("Y-1", sub[-1]), ("Y-2", sub["pre2"])):
            ratio = 100 * post / denom
            tmp = sub.assign(rri=ratio).dropna(subset=["rri"])
            agg = tmp.groupby(["event_id", "fire_status"]).rri.mean().unstack()
            if 0 not in agg.columns or 1 not in agg.columns:
                continue
            crri = agg[1] / agg[0]
            rows.append(dict(type=TYPE_NAME[t], denominator=label,
                             n_events=int(len(agg)),
                             burned_rri=float(agg[1].mean()), unburned_index=float(agg[0].mean()),
                             crri=float(crri.mean()),
                             net_pp=float((agg[1] - agg[0]).mean())))
        # two-year mean denominator where Y-2 exists
        if has_two[sub.index].any():
            sub2 = sub[sub["pre2"].notna()]
            denom2 = (sub2[-1] + sub2["pre2"]) / 2
            ratio = 100 * post[sub2.index] / denom2
            tmp = sub2.assign(rri=ratio).dropna(subset=["rri"])
            agg = tmp.groupby(["event_id", "fire_status"]).rri.mean().unstack()
            if 0 in agg.columns and 1 in agg.columns:
                crri = agg[1] / agg[0]
                rows.append(dict(type=TYPE_NAME[t], denominator="mean(Y-2,Y-1)",
                                 n_events=int(len(agg)),
                                 burned_rri=float(agg[1].mean()), unburned_index=float(agg[0].mean()),
                                 crri=float(crri.mean()),
                                 net_pp=float((agg[1] - agg[0]).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "p1_denominator_crri.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False), flush=True)
    return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="leave_year,benchmark,denominator")
    args = ap.parse_args()
    dt = pd.read_parquet(SUP / "train_1km_v2.parquet")
    print(f"rows {len(dt)}, sites {dt.site_id.nunique()}", flush=True)
    st = set(args.stages.split(","))
    if "leave_year" in st:
        leave_year_stage(dt)
    if "benchmark" in st:
        benchmark_stage(dt)
    if "denominator" in st:
        denominator_stage(dt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
