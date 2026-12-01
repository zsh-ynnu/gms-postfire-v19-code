"""Export climate and NPP map layers for the common forest grid from the v14 inputs."""
import csv
from pathlib import Path

import joblib
import numpy as np
import rasterio

from v14_regional_npp import FIT, GRID, OUT, WORLDS, climate_file, fit_hash, load_predictors

DEST = Path(__file__).resolve().parent
WORLDS_TO_MAP = ("baseline", "2060_ssp585", "2100_ssp585")


def main():
    rri = OUT / "legacy_forest_rri_and_deltas.tif"
    with rasterio.open(rri) as ds:
        mask = ds.read_masks(1) > 0
        ref = ds.crs, ds.transform, ds.shape
        profile = ds.profile.copy()
        profile.update(count=5, dtype="float32", nodata=-9999)
    rr, cc = np.nonzero(mask)
    assert len(rr) == 1_044_231
    tx = ref[1]
    lat = tx.f + (rr + .5) * tx.e
    area = np.sin(np.deg2rad(lat+abs(tx.e)/2)) - np.sin(np.deg2rad(lat-abs(tx.e)/2))
    with (DEST / "v14_regional_npp.csv").open(encoding="utf-8-sig") as file:
        existing = {r["world"]: r for r in csv.DictReader(file) if r["zone"] == "all"}
    checksum = fit_hash()
    assert all(checksum == existing[w]["model_sha256"] for w in WORLDS_TO_MAP)
    model = joblib.load(FIT)
    for key in ("pre", "post"):
        model[key].set_params(n_jobs=12)
    names = model["feats_pre"]
    climate = [c for c in names if c.startswith("bio")]
    static = names[len(climate):]
    assert names == climate + static and model["feats_post"] == names + ["age", "fire_status"]
    static_values = load_predictors(GRID/"1km_static.tif",static,rr,cc,ref)
    results = {}
    for world in WORLDS_TO_MAP:
        c = load_predictors(climate_file(world),climate,rr,cc,ref)
        x = np.column_stack((c,static_values))
        pre = model["pre"].predict(x)
        post = np.column_stack((x,np.ones(len(x),np.float32),np.ones(len(x),np.float32)))
        predictions = []
        for year in range(1,6):
            post[:,-2] = year
            predictions.append(model["post"].predict(post))
        avg = np.mean(predictions,axis=0)
        np.testing.assert_allclose(np.average(avg,weights=area),
                                   float(existing[world]["mean_post_npp"]),atol=1e-9,rtol=0)
        with rasterio.open(rri) as ds:
            np.testing.assert_allclose(100*avg/pre,ds.read(WORLDS.index(world)+1)[mask],atol=1e-5,rtol=0)
        results[world] = (avg,c[:,climate.index("bio1")],c[:,climate.index("bio12")])
        print(world, float(np.average(avg,weights=area)),flush=True)
    base, temp, precip = results["baseline"]
    mid, _, _ = results["2060_ssp585"]
    late, t2, p2 = results["2100_ssp585"]
    assert np.all(precip > 0)
    fields = {
        "late_ssp585_bio1_change_c": t2-temp,
        "late_ssp585_bio12_change_pct": 100*(p2-precip)/precip,
        "baseline_postfire_npp": base,
        "mid_ssp585_postfire_npp_change": mid-base,
        "late_ssp585_postfire_npp_change": late-base,
    }
    with rasterio.open(DEST/"v16_climate_npp_map_source.tif","w",**profile) as ds:
        for i,(label,values) in enumerate(fields.items(),1):
            layer = np.full(mask.shape,-9999,np.float32)
            layer[mask] = values
            assert np.isfinite(values).all()
            ds.write(layer,i)
            ds.set_band_description(i,label)
            print(label,np.quantile(values,[0,.02,.5,.98,1]),flush=True)


if __name__ == "__main__":
    main()
