"""Summarize absolute NPP on the same cells and from the same fit as regional RRI."""
from hashlib import file_digest
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "v9_work"))
from regional_rri_v9 import FIT, GRID, OUT, WORLDS, climate_file, fit_hash, load_predictors


def main():
    with rasterio.open(OUT / "legacy_forest_rri_and_deltas.tif") as ref:
        mask = ref.read_masks(1) > 0
        reference = ref.crs, ref.transform, ref.shape
        rr, cc = np.nonzero(mask)
        assert len(rr) == 1_044_231
    transform = reference[1]
    lat = transform.f + (rr + 0.5) * transform.e
    half = abs(transform.e) / 2
    area = 6371.007181**2 * np.deg2rad(transform.a) * (
        np.sin(np.deg2rad(lat + half)) - np.sin(np.deg2rad(lat - half))
    )
    zones = {"all": np.ones(len(rr), bool), "north": lat >= 20,
             "central": (lat >= 12) & (lat < 20), "south": lat < 12}
    model_hash = fit_hash()
    models = joblib.load(FIT)
    for key in ("pre", "post"):
        models[key].set_params(n_jobs=12)
    names = models["feats_pre"]
    climate = [key for key in names if key.startswith("bio")]
    static = [key for key in names if key not in climate]
    assert names == climate + static and models["feats_post"] == names + ["age", "fire_status"]
    sx = load_predictors(GRID / "1km_static.tif", static, rr, cc, reference)
    results = []
    for index, world in enumerate(WORLDS):
        cx = load_predictors(climate_file(world), climate, rr, cc, reference)
        x = np.column_stack((cx, sx))
        assert np.isfinite(x).all()
        pre = models["pre"].predict(x)
        post_input = np.column_stack((x, np.ones(len(x), np.float32), np.ones(len(x), np.float32)))
        post = []
        for year in range(1, 6):
            post_input[:, -2] = year
            post.append(models["post"].predict(post_input))
        post = np.array(post)
        avg = post.mean(axis=0)
        assert np.all(pre > 0) and np.isfinite(avg).all()
        with rasterio.open(OUT / "legacy_forest_rri_and_deltas.tif") as ref:
            np.testing.assert_allclose(100 * avg / pre, ref.read(index + 1)[mask], atol=1e-5, rtol=0)
        if index == 0:
            baseline = avg.copy()
        for zone, use in zones.items():
            w = area[use]
            shift = (avg - baseline)[use]
            before = float(np.average(pre[use], weights=w))
            after = float(np.average(avg[use], weights=w))
            within = dict(world=world, zone=zone, cells=int(use.sum()), area_km2=w.sum(),
                          prefire_npp=before, mean_post_npp=after,
                          change_from_baseline_npp=np.average(shift, weights=w),
                          decline_area_pct=100 * w[shift < 0].sum() / w.sum())
            since = {f"year_{year}_npp": np.average(post[year-1, use], weights=w) for year in range(1,6)}
            quantiles = dict(zip(("post_p10", "post_p50", "post_p90"), np.quantile(avg[use], [.1,.5,.9])))
            results.append(within | since | quantiles | {"model_sha256":model_hash})
        print(world, results[-4]["mean_post_npp"], flush=True)
    pd.DataFrame(results).to_csv(HERE / "v14_regional_npp.csv", index=False)


if __name__ == "__main__":
    main()
