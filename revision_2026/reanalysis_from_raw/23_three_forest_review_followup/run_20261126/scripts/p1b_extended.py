"""P1b — extended 6-10 year observed recovery window for the early cohort.

For 2003-2007 fires the masked NPP stack reaches Y+10, which is used to report
how far the trajectory can actually be tracked, the proportion of events that
survive a no-repeat-fire and full-validity screen, and how the five-year RRI
compares with a ten-year RRI.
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
SUP = RUN / "02_p0_support"
FOLDS = RUN / "01_p0_folds"
OUT = RUN / "06_p1_validation"
OUT.mkdir(parents=True, exist_ok=True)
YEARS = list(range(2001, 2023))
TYPE_NAME = {2: "EBF", 4: "DBF", 5: "MF"}
NPP_SCALE = 0.0001
OFFSETS = list(range(-1, 11))


def main() -> int:
    ev = pd.read_csv(FOLDS / "fold_assignment_v2.csv")
    ev = ev[ev.cohort == "2003_2007"].reset_index(drop=True)
    print(f"early events {len(ev)}", flush=True)
    with rasterio.open(SUP / "1km_npp_targetforest.tif") as ds:
        npp = ds.read()
    with rasterio.open(G1K / "1km_burn_frac.tif") as ds:
        burn = ds.read()

    def val(stack, year, r, c):
        if year not in YEARS:
            return np.nan
        v = float(stack[YEARS.index(year), int(r), int(c)])
        return v * NPP_SCALE if v > 0 else np.nan

    rows = []
    for rec in ev.itertuples():
        y = int(rec.fire_year)
        r, c = int(rec.cell_row), int(rec.cell_col)
        repeat = any(year in YEARS and burn[YEARS.index(year), r, c] > 0
                     for year in [y + k for k in range(1, 11)])
        rec_row = dict(event_id=rec.event_id, fire_year=y,
                       forest_type_pre=int(rec.forest_type_pre), repeat_10y=bool(repeat))
        for off in OFFSETS:
            rec_row[f"npp_{off}"] = val(npp, y + off, r, c)
        rows.append(rec_row)
    long = pd.DataFrame(rows)
    long.to_csv(OUT / "long_window_raw.csv", index=False, encoding="utf-8-sig")

    summary, traj = [], []
    for t in (2, 4, 5):
        sub = long[long.forest_type_pre == t]
        clean = sub[~sub.repeat_10y]
        rri5 = 100 * clean[[f"npp_{k}" for k in range(1, 6)]].mean(axis=1) / clean["npp_-1"]
        rri10 = 100 * clean[[f"npp_{k}" for k in range(1, 11)]].mean(axis=1) / clean["npp_-1"]
        summary.append(dict(type=TYPE_NAME[t], events=int(len(sub)),
                            no_repeat_10y=int(len(clean)),
                            share_no_repeat=float(len(clean) / max(len(sub), 1)),
                            valid_at_5=int(clean[[f"npp_{k}" for k in range(1, 6)]]
                                           .notna().all(axis=1).sum()),
                            valid_at_10=int(clean[[f"npp_{k}" for k in range(1, 11)]]
                                            .notna().all(axis=1).sum()),
                            rri5_median=float(rri5.median()),
                            rri10_median=float(rri10.median()),
                            n_rri5=int(rri5.notna().sum()), n_rri10=int(rri10.notna().sum())))
        for off in OFFSETS:
            v = clean[f"npp_{off}"]
            traj.append(dict(type=TYPE_NAME[t], offset=off, n=int(v.notna().sum()),
                             mean_npp=float(v.mean()), median_npp=float(v.median())))
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "long_window_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(traj).to_csv(OUT / "long_window_trajectory.csv", index=False, encoding="utf-8-sig")
    print(s.to_string(index=False), flush=True)
    print(pd.DataFrame(traj).pivot(index="offset", columns="type", values="mean_npp").round(3).to_string(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
