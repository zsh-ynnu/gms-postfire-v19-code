"""Summarize the v12 model and map evidence requested in the Word comments."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import rasterio

OUT = Path(__file__).resolve().parent
REV = OUT.parents[1]
RAW = REV / "reanalysis_from_raw"
RUN22 = RAW / "22_three_forest_rri_redesign"
FOLLOWUP = RAW / "23_three_forest_review_followup/run_20261126"
REGIONAL = REV / "v9_work/regional"
sys.path.insert(0, str(REGIONAL))
from burn_history_decline_geography import administration
sys.path.insert(0, str(RUN22 / "scripts"))
from run_scenarios import BIOS, STATIC, read_climate, read_static

def weighted_r2(y, p, w):
    return float(1 - np.average((y - p) ** 2, weights=w)
                 / np.average((y - np.average(y, weights=w)) ** 2, weights=w))

def main():
    events = pd.read_csv(RUN22 / "02_events/event_registry.csv")
    dnbr = pd.read_csv(FOLLOWUP / "07_p2_fire_severity/dnbr_event_panel_mcd43.csv")
    events = events.merge(dnbr[["event_id", "dnbr"]], on="event_id", validate="one_to_one")
    pairs = pd.read_csv(FOLLOWUP / "04_p0_pairs/paired_events_v2.csv")
    assert len(events) == 1380 and len(pairs) == 1157
    events["zone"] = np.select([events.lat >= 20, events.lat >= 12], ["North", "Central"], default="South")
    rows, cols = events.cell_row.to_numpy(), events.cell_col.to_numpy()
    variables = read_static(events)[["elev", "slope", "ph", "sand"]]
    clim = read_climate("baseline", events)
    events[variables.columns] = variables
    events["bio1"] = clim.bio1
    events["bio12"] = clim.bio12
    events["bio17"] = clim.bio17
    events["bio17_2100_ssp585"] = read_climate("2100_ssp585", events).bio17
    with rasterio.open(REGIONAL / "legacy_forest_rri_and_deltas.tif") as grid:
        mask = grid.read_masks(1) > 0
        pr, pc = np.nonzero(mask)
        _, _, prov_id, provinces = administration(grid, np.ones(grid.shape, dtype=bool))
        prov_grid = prov_id.reshape(grid.shape)
        events["country"] = [provinces[i][0] for i in prov_grid[rows,cols]]
        events["province"] = [provinces[i][1] for i in prov_grid[rows,cols]]
        lat = grid.transform.f + (pr + .5) * grid.transform.e
        area = (6371.007181 ** 2 * np.deg2rad(abs(grid.transform.a)) *
                (np.sin(np.deg2rad(lat + abs(grid.transform.e)/2)) -
                 np.sin(np.deg2rad(lat - abs(grid.transform.e)/2))))
        zone = np.select([lat >= 20, lat >= 12], ["North", "Central"], default="South")
        cells = pd.DataFrame(dict(cell_row=pr, cell_col=pc))
        site = read_static(cells)[["elev","slope","ph","sand"]]
        province = prov_grid[pr,pc]
        flags = grid.read(list(range(8,14)))[:, mask]
        geo = []
        for band, world in enumerate(["2060_ssp126","2060_ssp370","2060_ssp585",
                                      "2100_ssp126","2100_ssp370","2100_ssp585"]):
            for loc in ("All","North","Central","South"):
                selected = np.ones(len(area), dtype=bool) if loc=="All" else zone==loc
                selected_area, selected_delta = area[selected], flags[band][selected]
                for geography in ("country", "province"):
                    codes = pd.Series([provinces[i][0] if geography=="country" else
                                       ":".join(provinces[i]) for i in province[selected]])
                    for name, index in codes.groupby(codes).groups.items():
                        a = selected_area[index]
                        val = selected_delta[index]
                        geo.append(dict(world=world, zone=loc, geography=geography, name=name,
                                        total_km2=a.sum(), decline_km2=a[val<0].sum(),
                                        decline_pct=100*a[val<0].sum()/a.sum()))
        pd.DataFrame(geo).to_csv(OUT/"v13_country_decline.csv",index=False)
        rows_soil = []
        for region in ("North","Central","South"):
            for state, flg in [("decline",flags[-1]<0),("other",flags[-1]>=0)]:
                selected=(zone==region)&flg
                avg={k:np.average(site[k][selected],weights=area[selected]) for k in site}
                rows_soil.append(dict(zone=region,state=state,**avg))
        pd.DataFrame(rows_soil).to_csv(OUT/"v13_spatial_environment.csv",index=False)
    events.to_csv(OUT/"v13_fire_event_geography.csv",index=False)
    joined = pairs.merge(events, on="event_id", suffixes=("", "_event"), validate="one_to_one")
    type_code = {2:"EBF",4:"DBF",5:"MF"}
    variables = ["elev","slope","ph","sand","bio1","bio12","bio17","bio17_2100_ssp585"]
    means = joined.groupby("forest_type_pre")[variables].median()
    means.to_csv(OUT/"v13_paired_environment.csv")
    print("paired environment:", means.to_string())
    print("DBF geography:", joined[joined.forest_type_pre==4].groupby(["zone","country","province"]).size()
          .sort_values(ascending=False).head(12).to_string())
    print("fire sample geography:", events.groupby(["cohort","zone","country","province"]).size()
          .groupby(level=0, group_keys=False).nlargest(6).to_string())
    print("regional changes:", pd.DataFrame(geo).query("geography == 'country'").sort_values("decline_km2",ascending=False)
          .groupby(["world","zone"]).head(3).query("world == '2100_ssp585'").to_string(index=False))
    worlds = ["baseline","2060_ssp126","2060_ssp370","2060_ssp585","2100_ssp126","2100_ssp370","2100_ssp585"]
    entries = [dict(world=w, n=len(joined), n_burn_above_control=int((joined[f"burn_{w}"]>joined[f"ctrl_{w}"]).sum()),
                    mean_difference=(joined[f"burn_{w}"]-joined[f"ctrl_{w}"]).mean()) for w in worlds]
    pd.DataFrame(entries).to_csv(OUT/"v13_paired_burn_control_levels.csv",index=False)
    print("burned index > matched control:", entries)

    train = pd.read_parquet(FOLLOWUP / "02_p0_support/train_1km_v2.parquet")
    saved = joblib.load(FOLLOWUP / "03_p0_scale/models_1km_v2.joblib")
    print("model keys:", list(saved))
    pre, post = train[train.offset == -1], train[train.offset != -1].assign(age=lambda x:x.offset)
    stages = []
    for index, (model, data, features) in enumerate(zip(
        saved.values(), (pre, post), (BIOS + STATIC, BIOS + STATIC + ["age","fire_status"])
    )):
        assert model.n_features_in_==len(features)
        pred = model.predict(data[features].to_numpy(dtype=np.float32))
        for off in ([-1] if index==0 else [0,1,2,3,4,5]):
            sub = np.ones(len(data),dtype=bool) if off==0 else data.offset.to_numpy()==off
            stages.append(dict(offset=off,n=int(sub.sum()),
                               r2=weighted_r2(data.observed_npp.to_numpy()[sub],pred[sub],
                                              data.sample_weight.to_numpy()[sub])))
    pd.DataFrame(stages).to_csv(OUT/"v13_in_sample_r2.csv",index=False)
    print("in sample:", stages)

if __name__=="__main__":
    main()
