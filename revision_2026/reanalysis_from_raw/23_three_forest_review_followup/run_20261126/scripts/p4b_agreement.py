"""P4b — agreement between the Landsat EVI anomaly and the MOD17 NPP RRI."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RUN = Path(__file__).resolve().parents[1]
OUT = RUN / "09_p4_optical"
PAIRS = RUN / "04_p0_pairs"
TYPE = {2: "EBF", 4: "DBF", 5: "MF"}


def main() -> int:
    opt = pd.read_csv(OUT / "optical_anomaly_panel.csv")
    rri = pd.read_parquet(PAIRS / "site_rri_1km_v2.parquet",
                          columns=["site_id", "event_id", "fire_status", "world", "rri_y1", "rri5"])
    base = rri[(rri.world == "baseline") & (rri.fire_status == 1)].copy()
    base["site_id"] = base.event_id  # burned site_id equals event_id

    ev = opt[opt.fire_status == 1].copy()
    ev["evi_y1"] = 100 * ev.evi_1 / ev.evi_pre
    ev["evi_y5"] = 100 * ev[[f"evi_{k}" for k in range(1, 6)]].mean(axis=1) / ev.evi_pre
    m = ev.merge(base[["event_id", "rri_y1", "rri5"]], on="event_id", how="left")
    m = m.dropna(subset=["evi_y1", "rri_y1"])

    rows = []
    for t in (2, 4, 5):
        sub = m[m.forest_type_pre == t]
        if len(sub) < 10:
            rows.append(dict(type=TYPE[t], n=len(sub), note="too few"))
            continue
        for stage, evi_col, npp_col in (("Y+1", "evi_y1", "rri_y1"), ("5yr", "evi_y5", "rri5")):
            x = sub[evi_col].to_numpy()
            y = sub[npp_col].to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            r = float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 5 else np.nan
            direction = float(np.mean(np.sign(x[ok] - 100) == np.sign(y[ok] - 100)))
            rows.append(dict(type=TYPE[t], stage=stage, n=int(ok.sum()),
                             mean_evi=float(x[ok].mean()), mean_npp_rri=float(y[ok].mean()),
                             corr=r, direction_agreement=direction,
                             evi_below_100=float((x[ok] < 100).mean()),
                             npp_below_100=float((y[ok] < 100).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "optical_npp_agreement.csv", index=False, encoding="utf-8-sig")
    print(out.round(3).to_string(index=False), flush=True)
    (OUT / "p4_agreement_summary.json").write_text(json.dumps(
        out.to_dict(orient="records"), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
