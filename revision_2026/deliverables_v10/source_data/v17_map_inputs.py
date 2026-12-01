"""Export the full six-scenario atlas from the existing climate inputs and fitted NPP model."""
import csv
from pathlib import Path

import joblib
import numpy as np
import rasterio

from v14_regional_npp import FIT, GRID, OUT, WORLDS, climate_file, fit_hash, load_predictors

HERE = Path(__file__).resolve().parent


def main():
    with (HERE/"v14_regional_npp.csv").open(encoding="utf-8-sig") as file:
        summary = {r["world"]:r for r in csv.DictReader(file) if r["zone"]=="all"}
    climate_summary = {}
    with (HERE/"grid_climate.csv").open(encoding="utf-8-sig") as file:
        climate_summary = {r["world"]:r for r in csv.DictReader(file) if r["zone"]=="All"}
    checksum = fit_hash()
    assert all(checksum==summary[w]["model_sha256"] for w in WORLDS)
    fit = joblib.load(FIT)
    for key in ("pre","post"):
        fit[key].set_params(n_jobs=12)
    names = fit["feats_pre"]
    climate = [name for name in names if name.startswith("bio")]
    static = names[len(climate):]
    assert names == climate + static and fit["feats_post"] == names+["age","fire_status"]
    with rasterio.open(OUT/"legacy_forest_rri_and_deltas.tif") as rri:
        mask = rri.read_masks(1)>0
        rr,cc = np.nonzero(mask)
        assert len(rr)==1_044_231
        ref = rri.crs,rri.transform,rri.shape
        profile = rri.profile.copy()
        profile.update(count=19,dtype="float32",nodata=-9999)
        lat = rri.transform.f+(rr+.5)*rri.transform.e
        dx = abs(rri.transform.e)/2
        area = np.sin(np.deg2rad(lat+dx))-np.sin(np.deg2rad(lat-dx))
        s = load_predictors(GRID/"1km_static.tif",static,rr,cc,ref)
        with rasterio.open(HERE/"v17_scenario_map_source.tif","w",**profile) as output:
            def write(band, label, values):
                assert np.isfinite(values).all()
                layer = np.full(mask.shape,-9999,np.float32)
                layer[mask] = values
                output.write(layer,band)
                output.set_band_description(band,label)

            for i,w in enumerate(WORLDS):
                c = load_predictors(climate_file(w),climate,rr,cc,ref)
                t,p = [c[:,climate.index(k)].astype("float64") for k in ("bio1","bio12")]
                x = np.column_stack((c,s))
                pre = fit["pre"].predict(x)
                post = np.column_stack((x,np.ones((len(x),2),np.float32)))
                per_year = []
                for year in range(1,6):
                    post[:,-2]=year
                    per_year.append(fit["post"].predict(post))
                average = np.mean(per_year,axis=0)
                np.testing.assert_allclose(100*average/pre,rri.read(i+1)[mask],rtol=0,atol=1e-5)
                m = np.average(average,weights=area)
                np.testing.assert_allclose(m,float(summary[w]["mean_post_npp"]),rtol=0,atol=1e-9)
                for v,key in [(t,"temperature_c"),(p,"precipitation_mm")]:
                    np.testing.assert_allclose(np.average(v,weights=area),
                        float(climate_summary[w][key]),rtol=0,atol=.0001)
                if i==0:
                    baseline,temp,precip = average,t,p
                    assert np.all(precip>0)
                    write(1,"baseline_postfire_npp",baseline)
                else:
                    write(1+i,f"{w}_temperature_change_c",t-temp)
                    write(7+i,f"{w}_precipitation_change_pct",100*(p-precip)/precip)
                    write(13+i,f"{w}_postfire_npp_change",average-baseline)
                print(w,round(m,9),flush=True)


if __name__=="__main__":
    main()
