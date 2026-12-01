"""P0.3 — refit both scales on the corrected support and redo the scale decision.

Applies the pre-registered rules on the year-1 and five-year quantities:
  * five-year RRI RMSE increase of 1 km over 500 m <= 10 %
  * burned-minus-unburned bias at year 1 and at five years <= max(0.5 pp, 20 % of
    the observed group difference)
plus the coverage/variety conditions (events and spatial blocks per type).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
RUN22 = RAW / "22_three_forest_rri_redesign"
SUP = RUN / "02_p0_support"
OUT = RUN / "03_p0_scale"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RUN22 / "scripts"))
import fit_models as fm  # noqa: E402

fm.MODELS = OUT
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}


def net_table(cv: pd.DataFrame, offset: int | None) -> pd.DataFrame:
    sub = cv if offset is None else cv[cv.offset == offset]
    agg = sub.groupby(["site_id"]).agg(rri_hat=("rri_hat", "mean"),
                                       rri_obs=("rri_obs", "mean"),
                                       fire_status=("fire_status", "first"),
                                       pair_id=("pair_id", "first"),
                                       forest_type_pre=("forest_type_pre", "first")).reset_index()
    wide = agg.pivot_table(index=["pair_id", "forest_type_pre"], columns="fire_status",
                           values=["rri_hat", "rri_obs"]).reset_index()
    wide.columns = ["pair_id", "forest_type_pre", "hat0", "hat1", "obs0", "obs1"]
    wide["net_hat"] = wide.hat1 - wide.hat0
    wide["net_obs"] = wide.obs1 - wide.obs0
    return wide


def main() -> int:
    import joblib
    results = {}
    for stem, label in (("train_1km_v2", "1km"), ("train_500m_v2", "500m")):
        dt = pd.read_parquet(SUP / f"{stem}.parquet")
        res = fm.fit_scale(dt, label)
        joblib.dump(res["models"], OUT / f"models_{label}_v2.joblib")
        res["by_type"].to_csv(OUT / f"validation_rri5_by_type_{label}_v2.csv", index=False)
        res["stage"].to_csv(OUT / f"validation_rri_by_stage_{label}_v2.csv", index=False)
        res["net"].to_csv(OUT / f"validation_net_by_type_{label}_v2.csv", index=False)
        res["fold_net"].to_csv(OUT / f"validation_net_by_event_{label}_v2.csv", index=False)
        res["cv"].to_parquet(OUT / f"holdout_predictions_{label}_v2.parquet", index=False)
        results[label] = res
        print(f"\n[{label}] five-year RRI by type\n", res["by_type"].to_string(index=False), flush=True)
        print(f"[{label}] five-year paired net\n", res["net"].to_string(index=False), flush=True)

    # ---- year-1 and five-year net bias --------------------------------
    rows = []
    for label, res in results.items():
        cv = res["cv"]
        for t in (2, 4, 5):
            n5 = net_table(cv, None)
            n5 = n5[n5.forest_type_pre == t]
            n1 = net_table(cv, 1)
            n1 = n1[n1.forest_type_pre == t]
            gap5 = float(n5.net_obs.mean())
            rows.append(dict(scale=label, type=TYPE_NAME[t], n_events=int(len(n5)),
                             net_bias_5yr=float((n5.net_hat - n5.net_obs).mean()),
                             net_rmse_5yr=float(np.sqrt(((n5.net_hat - n5.net_obs) ** 2).mean())),
                             observed_gap_5yr=gap5,
                             net_bias_y1=float((n1.net_hat - n1.net_obs).mean()),
                             net_rmse_y1=float(np.sqrt(((n1.net_hat - n1.net_obs) ** 2).mean())),
                             observed_gap_y1=float(n1.net_obs.mean())))
    bias = pd.DataFrame(rows)

    # ---- scale decision -------------------------------------------------
    rmse = results["1km"]["by_type"].merge(results["500m"]["by_type"],
                                           on="forest_type_pre", suffixes=("_1km", "_500m"))
    rmse["rmse_increase"] = rmse.rmse_1km / rmse.rmse_500m - 1
    b1 = bias[bias.scale == "1km"].rename(columns={"type": "type_name"})
    b5 = bias[bias.scale == "500m"].set_index("type")
    dec = rmse.copy()
    dec["type_name"] = dec.forest_type_pre.map(TYPE_NAME)
    dec = dec.merge(bias[bias.scale == "1km"][["type", "net_bias_5yr", "net_bias_y1",
                                               "observed_gap_5yr", "observed_gap_y1"]]
                    .rename(columns={"type": "type_name"}), on="type_name", how="left")
    dec["bias_limit_5yr"] = np.maximum(0.5, 0.20 * dec.observed_gap_5yr.abs())
    dec["bias_limit_y1"] = np.maximum(0.5, 0.20 * dec.observed_gap_y1.abs())
    dec["pass_rmse"] = dec.rmse_increase <= 0.10
    dec["pass_bias_5yr"] = dec.net_bias_5yr.abs() <= dec.bias_limit_5yr
    dec["pass_bias_y1"] = dec.net_bias_y1.abs() <= dec.bias_limit_y1
    dec["pass_1km"] = dec.pass_rmse & dec.pass_bias_5yr & dec.pass_bias_y1
    dec.to_csv(OUT / "scale_decision_v2.csv", index=False)
    bias.to_csv(OUT / "scale_net_bias_v2.csv", index=False)

    # coverage conditions
    cov = []
    for label, res in results.items():
        cv = res["cv"]
        for t in (2, 4, 5):
            sub = cv[cv.forest_type_pre == t]
            cov.append(dict(scale=label, type=TYPE_NAME[t],
                            events=int(sub.pair_id.nunique()),
                            blocks=int(sub.fold.nunique())))
    pd.DataFrame(cov).to_csv(OUT / "scale_coverage_v2.csv", index=False)

    print("\nSCALE DECISION (v2)\n", dec[["type_name", "rmse_1km", "rmse_500m", "rmse_increase",
                                          "net_bias_5yr", "net_bias_y1", "pass_rmse",
                                          "pass_bias_5yr", "pass_bias_y1", "pass_1km"]]
          .to_string(index=False), flush=True)
    (OUT / "scale_decision_v2.json").write_text(
        json.dumps(json.loads(dec.to_json(orient="records")), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
