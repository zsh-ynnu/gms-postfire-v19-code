"""P4 — independent optical evidence: same-season Landsat EVI around each fire.

Builds one seasonal (Feb 1 - May 31) cloud-masked EVI median composite per year
from Landsat 5/7/8 surface reflectance, samples a stratified event sample and its
matched controls in Y-1..Y+5, and compares the optical anomaly with the MOD17 RRI.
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
OUT = RUN / "09_p4_optical"
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = RUN / "01_p0_folds"
PAIRS = RUN / "04_p0_pairs"
YEARS = list(range(2001, 2023))
CHUNK = 300
N_EVENTS = 240


def main() -> int:
    import ee
    import os
    ee.Initialize(project=os.environ["GMS_EE_PROJECT"])
    ee.data.setDeadline(900000)

    ev = pd.read_csv(FOLDS / "fold_assignment_v2.csv")[["event_id", "cohort", "fire_year", "forest_type_pre"]]
    reg = pd.read_csv(RAW / "22_three_forest_rri_redesign/02_events/event_registry.csv")[["event_id", "lon", "lat"]]
    ev = ev.merge(reg, on="event_id", how="left")
    ctrl = pd.read_csv(FOLDS / "control_matches_v2.csv")

    # stratified sample of events: type x fire year
    rng = np.random.default_rng(20261126)
    per = max(1, N_EVENTS // 15)
    parts = []
    for (t, y), g in ev.groupby(["forest_type_pre", "fire_year"]):
        parts.append(g.sample(min(len(g), per), random_state=20261126))
    sample = pd.concat(parts, ignore_index=True)
    print(f"sampled events: {len(sample)}", flush=True)

    # controls: cell centres of the matched controls of the sampled events
    a, _, c, _, e, f = 0.0083333333, 0, 91.99986002315, 0, -0.0083333333, 28.999860635150007
    cs = ctrl[ctrl.event_id.isin(sample.event_id)].copy()
    cs["lon"] = c + a * (cs.cell_col + 0.5)
    cs["lat"] = f + e * (cs.cell_row + 0.5)
    cs["fire_status"] = 0
    s = sample.copy()
    s["fire_status"] = 1
    pts = pd.concat([s[["event_id", "fire_year", "lon", "lat", "fire_status", "forest_type_pre"]],
                     cs[["event_id", "fire_year", "lon", "lat", "fire_status", "forest_type_pre"]]],
                    ignore_index=True)
    pts["site_id"] = pts.event_id.astype(str) + "_" + pts.fire_status.astype(str) + "_" + \
        pts.lon.round(5).astype(str) + "_" + pts.lat.round(5).astype(str)
    pts = pts.drop_duplicates("site_id").reset_index(drop=True)
    print(f"sample points (events + controls): {len(pts)}", flush=True)

    def mask_sr(img):
        qa = img.select("QA_PIXEL")
        cloud = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
        shadow = qa.bitwiseAnd(1 << 4).eq(0)
        return img.updateMask(cloud).updateMask(shadow)

    def evi(img, nir, red, blue):
        b = lambda name: img.select(name).multiply(2.75e-05).subtract(0.2)
        n, r, bl = b(nir), b(red), b(blue)
        val = n.subtract(r).multiply(2.5).divide(n.add(r.multiply(6)).subtract(bl.multiply(7.5)).add(1))
        return val.clamp(-0.2, 1.0).rename("EVI")

    def annual_evi(year: int):
        start, end = f"{year}-02-01", f"{year}-05-31"
        l5 = (ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterDate(start, end)
              .filterBounds(ee.Geometry.Rectangle([92, 5, 110, 29])).map(mask_sr)
              .map(lambda i: evi(i, "SR_B4", "SR_B3", "SR_B2")))
        l7 = (ee.ImageCollection("LANDSAT/LE07/C02/T1_L2").filterDate(start, end)
              .filterBounds(ee.Geometry.Rectangle([92, 5, 110, 29])).map(mask_sr)
              .map(lambda i: evi(i, "SR_B4", "SR_B3", "SR_B2")))
        l8 = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterDate(start, end)
              .filterBounds(ee.Geometry.Rectangle([92, 5, 110, 29])).map(mask_sr)
              .map(lambda i: evi(i, "SR_B5", "SR_B4", "SR_B2")))
        if year <= 2011:
            col = l5.merge(l7).merge(l8)
        elif year <= 2012:
            col = l7.merge(l8)
        else:
            col = l8.merge(l7)
        return col.median().rename(f"EVI_{year}")

    print("building annual EVI composites", flush=True)
    t0 = time.time()
    stack = ee.Image.cat([annual_evi(y) for y in YEARS])
    print(f"stack built in {time.time()-t0:.0f}s", flush=True)

    rows = []
    for i in range(0, len(pts), CHUNK):
        chunk = pts.iloc[i:i + CHUNK]
        feats = [ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"site_id": r.site_id})
                 for r in chunk.itertuples()]
        sampled = stack.reduceRegions(collection=ee.FeatureCollection(feats),
                                      reducer=ee.Reducer.first(), scale=30,
                                      crs="EPSG:4326", tileScale=4).getInfo()
        for ft in sampled["features"]:
            rows.append(ft["properties"])
        print(f"  {i+len(chunk)}/{len(pts)} points ({time.time()-t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows).merge(pts, on="site_id", how="left")
    for y in YEARS:
        df[f"EVI_{y}"] = pd.to_numeric(df[f"EVI_{y}"], errors="coerce")
    df.to_parquet(OUT / "independent_optical_panel.parquet", index=False)
    print(f"optical panel rows {len(df)}", flush=True)

    # anomaly relative to Y-1 and comparison with NPP RRI on the same sites
    acc = []
    for rec in df.itertuples():
        y = int(rec.fire_year)
        base = getattr(rec, f"EVI_{y-1}", np.nan)
        row = dict(site_id=rec.site_id, event_id=rec.event_id, fire_status=int(rec.fire_status),
                   forest_type_pre=int(rec.forest_type_pre), fire_year=y, evi_pre=base)
        for k in range(1, 6):
            v = getattr(rec, f"EVI_{y+k}", np.nan)
            row[f"evi_{k}"] = v
        acc.append(row)
    panel = pd.DataFrame(acc)
    panel.to_csv(OUT / "optical_anomaly_panel.csv", index=False, encoding="utf-8-sig")
    summary = []
    for t in (2, 4, 5):
        for status in (1, 0):
            sub = panel[(panel.forest_type_pre == t) & (panel.fire_status == status)].dropna(subset=["evi_pre"])
            if sub.empty:
                continue
            rel = {k: 100 * sub[f"evi_{k}"].mean() / sub.evi_pre.mean() for k in range(1, 6)}
            summary.append(dict(type={2: "EBF", 4: "DBF", 5: "MF"}[t],
                                group="burned" if status else "unburned",
                                n_sites=int(len(sub)),
                                **{f"evi_rri_{k}": rel[k] for k in range(1, 6)}))
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "optical_npp_agreement.csv", index=False, encoding="utf-8-sig")
    print(s.round(2).to_string(index=False), flush=True)
    (OUT / "p4_summary.json").write_text(json.dumps(dict(
        events=int(len(sample)), points=int(len(pts)), years=len(YEARS)), indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
