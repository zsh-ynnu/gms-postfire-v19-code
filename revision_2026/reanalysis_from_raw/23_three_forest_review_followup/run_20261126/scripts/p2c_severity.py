"""P2c — severity stratification with the complete MCD43A4 dNBR panel."""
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
OUT = RUN / "07_p2_fire_severity"
PAIRS = RUN / "04_p0_pairs"
FOLDS = RUN / "01_p0_folds"
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
WORLDS = ["2060_ssp126", "2060_ssp370", "2060_ssp585",
          "2100_ssp126", "2100_ssp370", "2100_ssp585"]


def main() -> int:
    panel = pd.read_parquet(OUT / "dnbr_event_panel_mcd43.parquet")[
        ["event_id", "nbr_pre", "nbr_post", "dnbr"]]
    pairs = pd.read_csv(PAIRS / "paired_events_v2.csv")
    df = pairs.merge(panel, on="event_id", how="left")
    print(f"paired events {len(df)}, with dNBR {df.dnbr.notna().sum()}", flush=True)

    # severity classes by tertile within forest type
    df["sev_class"] = ""
    edges = {}
    for t in (2, 4, 5):
        m = df.forest_type_pre == t
        q1, q2 = df.loc[m, "dnbr"].quantile([1 / 3, 2 / 3])
        edges[TYPE_NAME[t]] = [float(q1), float(q2)]
        df.loc[m & (df.dnbr <= q1), "sev_class"] = "low"
        df.loc[m & (df.dnbr > q1) & (df.dnbr <= q2), "sev_class"] = "mid"
        df.loc[m & (df.dnbr > q2), "sev_class"] = "high"

    rows = []
    for t in (2, 4, 5):
        for cls in ("low", "mid", "high"):
            sub = df[(df.forest_type_pre == t) & (df.sev_class == cls)]
            if sub.empty:
                continue
            for w in WORLDS:
                col = f"net_{w}"
                if col not in sub:
                    continue
                vals = sub[col].dropna()
                if vals.empty:
                    continue
                rng = np.random.default_rng(20261126)
                boots = [rng.choice(vals.to_numpy(), size=len(vals), replace=True).mean()
                         for _ in range(500)]
                rows.append(dict(type=TYPE_NAME[t], severity_class=cls, world=w,
                                 n_events=int(len(vals)),
                                 mean_dnbr=float(sub.dnbr.mean()),
                                 net_effect=float(vals.mean()),
                                 lo=float(np.percentile(boots, 2.5)),
                                 hi=float(np.percentile(boots, 97.5))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "severity_stratified_net.csv", index=False, encoding="utf-8-sig")
    print(out[out.world == "2100_ssp585"].round(2).to_string(index=False), flush=True)

    # severity slope: does net effect depend on dNBR?  simple weighted regression
    slopes = []
    for t in (2, 4, 5):
        sub = df[df.forest_type_pre == t].dropna(subset=["dnbr"])
        for w in WORLDS:
            x = sub.dnbr.to_numpy()
            y = sub[f"net_{w}"].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 20:
                continue
            b, a = np.polyfit(x[ok], y[ok], 1)
            slopes.append(dict(type=TYPE_NAME[t], world=w, slope_pp_per_dnbr=float(b),
                               n=int(ok.sum())))
    sl = pd.DataFrame(slopes)
    sl.to_csv(OUT / "severity_slope.csv", index=False, encoding="utf-8-sig")
    print("\nseverity slope (pp per unit dNBR):", flush=True)
    print(sl.pivot(index="world", columns="type", values="slope_pp_per_dnbr").round(2).to_string(), flush=True)

    # balance: pre-fire covariates by severity class
    bal = []
    for t in (2, 4, 5):
        for cls in ("low", "mid", "high"):
            sub = df[(df.forest_type_pre == t) & (df.sev_class == cls)]
            if sub.empty:
                continue
            bal.append(dict(type=TYPE_NAME[t], severity_class=cls, n=len(sub),
                            mean_dnbr=float(sub.dnbr.mean()),
                            nbr_pre=float(sub.nbr_pre.mean()),
                            net_baseline=float(sub["net_baseline"].mean())
                            if "net_baseline" in sub else np.nan))
    pd.DataFrame(bal).to_csv(OUT / "severity_matching_balance.csv", index=False, encoding="utf-8-sig")
    (OUT / "severity_summary.json").write_text(json.dumps(
        dict(edges_dnbr=edges, n_with_dnbr=int(df.dnbr.notna().sum()),
             share_above_0_1=float((df.dnbr > 0.1).mean())), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
