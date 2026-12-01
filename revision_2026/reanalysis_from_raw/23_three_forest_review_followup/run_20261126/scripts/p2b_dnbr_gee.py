"""P2b — same-season NBR from MCD43A4 for every event (pre-fire vs post-fire).

Builds one seasonal median NBR composite per year (Feb 1 - May 31, the GMS fire
season) from the daily 500 m BRDF-adjusted reflectance product, then samples the
event point in Y-1 and Y+1.  dNBR = NBR(Y-1) - NBR(Y+1) (positive = browning).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

RUN = Path(__file__).resolve().parents[1]
RAW = RUN.parent.parent
OUT = RUN / "07_p2_fire_severity"
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = RUN / "01_p0_folds"
RUN22 = RAW / "22_three_forest_rri_redesign"

YEARS = list(range(2002, 2020))
CHUNK = 200


def main() -> int:
    import ee
    import os
    ee.Initialize(project=os.environ["GMS_EE_PROJECT"])
    ee.data.setDeadline(600000)

    ev = pd.read_csv(FOLDS / "fold_assignment_v2.csv")[["event_id", "cohort", "fire_year",
                                                        "forest_type_pre", "cell_row", "cell_col"]]
    reg = pd.read_csv(RUN22 / "02_events" / "event_registry.csv")[["event_id", "lon", "lat"]]
    ev = ev.merge(reg, on="event_id", how="left")
    ev = ev[(ev.fire_year >= 2003) & (ev.fire_year <= 2018)].reset_index(drop=True)
    print(f"events to sample: {len(ev)}", flush=True)

    def annual_nbr(year: int):
        start = f"{year}-02-01"
        end = f"{year}-05-31"
        col = (ee.ImageCollection("MODIS/061/MCD43A4")
               .filterDate(start, end)
               .select(["Nadir_Reflectance_Band2", "Nadir_Reflectance_Band7",
                        "BRDF_Albedo_Band_Mandatory_Quality_Band2"]))
        def to_nbr(img):
            good = img.select("BRDF_Albedo_Band_Mandatory_Quality_Band2").lte(1)
            nbr = img.normalizedDifference(["Nadir_Reflectance_Band2",
                                            "Nadir_Reflectance_Band7"]).rename("NBR")
            return nbr.updateMask(good)
        return col.map(to_nbr).median().rename(f"NBR_{year}")

    stack = ee.Image.cat([annual_nbr(y) for y in YEARS])
    print(f"stack bands: {len(YEARS)}", flush=True)

    rows = []
    t0 = time.time()
    for i in range(0, len(ev), CHUNK):
        chunk = ev.iloc[i:i + CHUNK]
        feats = [ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"event_id": r.event_id})
                 for r in chunk.itertuples()]
        fc = ee.FeatureCollection(feats)
        sampled = stack.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=500,
                                      crs="EPSG:4326").getInfo()
        for f in sampled["features"]:
            props = f["properties"]
            rows.append(props)
        print(f"  {i + len(chunk)}/{len(ev)} events ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows).merge(ev, on="event_id", how="left")
    for y in YEARS:
        df[f"NBR_{y}"] = pd.to_numeric(df[f"NBR_{y}"], errors="coerce")
    pre = [f"NBR_{int(y)-1}" for y in df.fire_year]
    post = [f"NBR_{int(y)+1}" for y in df.fire_year]
    df["nbr_pre"] = [df.at[i, c] for i, c in zip(df.index, pre)]
    df["nbr_post"] = [df.at[i, c] for i, c in zip(df.index, post)]
    df["dnbr"] = df.nbr_pre - df.nbr_post
    df.to_parquet(OUT / "dnbr_event_panel_mcd43.parquet", index=False)
    df[["event_id", "cohort", "fire_year", "forest_type_pre", "nbr_pre", "nbr_post", "dnbr"]].to_csv(
        OUT / "dnbr_event_panel_mcd43.csv", index=False, encoding="utf-8-sig")
    ok = df.dropna(subset=["dnbr"])
    print(f"\nsampled with dNBR: {len(ok)}/{len(df)}", flush=True)
    print(ok.groupby(["cohort", "forest_type_pre"]).dnbr.describe()[["count", "mean", "50%"]]
          .round(3).to_string(), flush=True)
    thresh = (ok.dnbr > 0.1).mean()
    print(f"share with dNBR > 0.1: {thresh:.1%}", flush=True)
    (OUT / "dnbr_mcd43_summary.json").write_text(json.dumps(dict(
        events=int(len(df)), with_dnbr=int(len(ok)),
        share_above_0_1=float(thresh),
        median_dnbr=float(ok.dnbr.median()),
        by_cohort=ok.groupby("cohort").dnbr.median().to_dict()), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
