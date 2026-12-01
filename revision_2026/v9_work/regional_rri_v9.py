"""Regional grid RRI for the revision, with paired masks and area denominators."""
from pathlib import Path
import json
import hashlib

import joblib
import numpy as np
import pandas as pd
import rasterio


WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
RAW = ROOT / "revision_2026" / "reanalysis_from_raw"
OLD = RAW / "22_three_forest_rri_redesign"
NEW = RAW / "23_three_forest_review_followup" / "run_20261126"
OUT = WORK / "regional"
WORLDS = ["baseline"] + [f"{t}_ssp{s}" for t in ("2060", "2100") for s in ("126", "370", "585")]
STACKS = OLD / "01_climate" / "stacks"
GRID = OLD / "03_grids" / "grid1k"
def legacy_mask_path():
    return next((ROOT / "history" / "data").rglob("RRI0010.tif"))
FIT = NEW / "03_p0_scale" / "models_1km_v2.joblib"


def fit_hash():
    with FIT.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    manifest = json.loads((NEW / "outputs" / "locked_model_manifest.json").read_text(encoding="utf-8"))
    assert actual == manifest["model_hashes"]["1km"]
    return actual


def climate_file(world):
    return STACKS / f"{world}_18.tif"


def load_predictors(path, needed, rr, cc, reference):
    with rasterio.open(path) as ds:
        assert (ds.crs, ds.transform, ds.shape) == reference
        values = []
        for name in needed:
            layer = ds.read(ds.descriptions.index(name) + 1, masked=True)[rr, cc]
            values.append(layer.astype(np.float32).filled(np.nan))
    return np.column_stack(values)


def summarize(domain, group_name, subset, weights, predictions):
    result = []
    pre = predictions["baseline"][subset]
    a = weights[subset]
    for world, vals in predictions.items():
        post = vals[subset]
        delta = post[:, 0] - pre[:, 0]
        area = a.sum()
        neg = delta < 0
        large = delta <= -2
        pos = delta > 0
        m = dict(
            domain=domain, group=group_name, world=world, cells=len(a), area_km2=area,
            mean_rri=post[:, 0].mean(), delta_pp=delta.mean(),
            relative_change_pct=100 * delta.mean() / pre[:, 0].mean(),
            area_weighted_rri=np.average(post[:, 0], weights=a),
            area_weighted_delta_pp=np.average(delta, weights=a),
            neg_cells=neg.sum(), neg_area_km2=a[neg].sum(),
            neg_area_pct=100 * a[neg].sum() / area,
            at_least_2pp_loss_area_pct=100 * a[large].sum() / area,
            gain_area_pct=100 * a[pos].sum() / area,
            no_change_area_pct=100 * a[~(neg | pos)].sum() / area,
            zero_or_negative_rri_cells=(post[:, 0] <= 0).sum(),
            delta_min_pp=delta.min(), delta_max_pp=delta.max(),
        )
        m.update({f"rri_year{k}": post[:, k].mean() for k in range(1, 6)})
        result.append(m)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    with rasterio.open(climate_file("baseline")) as ref:
        reference = ref.crs, ref.transform, ref.shape
        profile = ref.profile.copy()
    crs, transform, shape = reference
    legacy_grid = np.zeros(shape, dtype=bool)
    with rasterio.open(legacy_mask_path()) as src:
        old = src.read(1, masked=True)
        source = (~np.ma.getmaskarray(old) & np.isfinite(old.data) & (old.data > 0)).astype("uint8")
        old_mean = float(old.data[source == 1].astype("float64").mean())
        old_n = int(source.sum())
        assert src.crs == crs and src.transform.b == src.transform.d == transform.b == transform.d == 0
        lon = transform.c + (np.arange(shape[1]) + .5) * transform.a
        lat = transform.f + (np.arange(shape[0]) + .5) * transform.e
        old_r = np.floor((lat - src.transform.f) / src.transform.e).astype(int)
        old_c = np.floor((lon - src.transform.c) / src.transform.a).astype(int)
        vr, vc = (old_r >= 0) & (old_r < src.height), (old_c >= 0) & (old_c < src.width)
        legacy_grid[np.ix_(vr, vc)] = source[np.ix_(old_r[vr], old_c[vc])]
    assert old_n == 3616554 and 900000 < int(legacy_grid.sum()) < 1200000
    hist = pd.read_parquet(NEW / "05_p0_maps" / "map_cells_main.parquet", columns=["cell_row", "cell_col"])
    historical = np.zeros(shape, dtype=bool)
    historical[hist.cell_row, hist.cell_col] = True
    rr, cc = np.nonzero((legacy_grid > 0) | historical)
    raw_legacy = legacy_grid[rr, cc] > 0
    raw_hist = historical[rr, cc]
    print("candidate counts", len(rr), "legacy", raw_legacy.sum(), "historically burned", raw_hist.sum(), flush=True)
    source_hash = fit_hash()
    models = joblib.load(FIT)
    for key in ("pre", "post"):
        models[key].set_params(n_jobs=12)
    pre_vars = models["feats_pre"]
    post_vars = models["feats_post"]
    assert list(post_vars) == [*pre_vars, "age", "fire_status"]
    climate_names = [x for x in pre_vars if x.startswith("bio")]
    static_names = [x for x in pre_vars if x not in climate_names]
    assert [*climate_names, *static_names] == list(pre_vars)

    sx = load_predictors(GRID / "1km_static.tif", static_names, rr, cc, reference)
    complete = np.isfinite(sx).all(axis=1)
    available = {"static": int(complete.sum())}
    for world in WORLDS:
        cx = load_predictors(climate_file(world), climate_names, rr, cc, reference)
        single_valid = np.isfinite(cx).all(axis=1)
        available[world] = int(single_valid.sum())
        complete &= single_valid
    r, c = rr[complete], cc[complete]
    sx = sx[complete]
    same = {"legacy_forest": raw_legacy[complete], "historically_burned": raw_hist[complete]}
    print("shared counts", {k: int(v.sum()) for k, v in same.items()}, flush=True)
    latitude = transform.f + (r + .5) * transform.e
    half_y = abs(transform.e) / 2
    weights = (6371.007181 ** 2 * np.deg2rad(transform.a) *
               (np.sin(np.deg2rad(latitude + half_y)) - np.sin(np.deg2rad(latitude - half_y))))
    region = np.where(latitude >= 20, "North", np.where(latitude >= 12, "Central", "South"))

    predictions = {}
    for world in WORLDS:
        cx = load_predictors(climate_file(world), climate_names, r, c, reference)
        x = np.column_stack((cx, sx))
        pre = models["pre"].predict(x)
        assert np.isfinite(pre).all() and (pre > 0).all()
        insert = np.column_stack([x, np.zeros(len(x), dtype=np.float32), np.ones(len(x), dtype=np.float32)])
        values = np.empty((len(r), 6), dtype=np.float64)
        for year in range(1, 6):
            insert[:, -2] = year
            values[:, year] = 100.0 * models["post"].predict(insert) / pre
        values[:, 0] = values[:, 1:].mean(axis=1)
        assert np.isfinite(values).all()
        predictions[world] = values
        print("predicted", world, flush=True)
    rows = []
    for domain, subset in same.items():
        rows.extend(summarize(domain, "All", subset, weights, predictions))
        for group_name in ("North", "Central", "South"):
            sub = subset & (region == group_name)
            if sub.any():
                rows.extend(summarize(domain, group_name, sub, weights, predictions))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "regional_rri.csv", index=False)
    piv = tab.query("world != 'baseline'").groupby(["domain", "world"], sort=False)
    for _, group in piv:
        whole, parts = group[group.group == "All"].iloc[0], group[group.group != "All"]
        assert int(parts.cells.sum()) == whole.cells
        assert abs(parts.neg_area_km2.sum() - whole.neg_area_km2) < 1e-7
        assert abs(whole.neg_area_pct + whole.gain_area_pct + whole.no_change_area_pct - 100) < 1e-7
    profile.update(dtype="float32", nodata=-9999.0, count=13, compress="deflate", predictor=3)
    with rasterio.open(OUT / "legacy_forest_rri_and_deltas.tif", "w", **profile) as f:
        leg = same["legacy_forest"]
        b = 0
        for world in WORLDS:
            layer = np.full(shape, -9999, np.float32)
            layer[r[leg], c[leg]] = predictions[world][leg, 0]
            b += 1
            f.write(layer, b)
            f.set_band_description(b, world + "_RRI5_pct")
        for world in WORLDS[1:]:
            layer = np.full(shape, -9999, np.float32)
            layer[r[leg], c[leg]] = predictions[world][leg, 0] - predictions["baseline"][leg, 0]
            b += 1
            f.write(layer, b)
            f.set_band_description(b, world + "_delta_RRI5_pp")
    (OUT / "manifest.json").write_text(json.dumps(dict(
        original_baseline_cells=old_n, original_baseline_mean=old_mean,
        original_mask_rule="1 km cell centres on the valid positive baseline RRI0010 footprint (nearest-neighbour geometry)",
        old_rri_values_used_for_new_predictions=False, model_sha256=source_hash,
        regional_domain="intersection across seven complete climate stacks and static model inputs",
        coverage_available_input_cells=available,
        candidate_legacy_cells=int(raw_legacy.sum()), candidate_historical_cells=int(raw_hist.sum()),
        retained_cells={k: int(v.sum()) for k, v in same.items()},
        scenario_denominator="predicted pre-fire NPP under each own climate",
        annual_age=[1, 2, 3, 4, 5], fire_status=1,
        climate_source="same five-GCM average CHELSA stacks as latest analysis",
        area="spherical 30 arc-sec cell area, negative if strictly below zero in double precision",
        subregions="north >=20 deg N, south <12 deg N, central otherwise",
    ), indent=2), encoding="utf-8")
    print(tab.query("group == 'All'")[["domain", "world", "cells", "mean_rri", "delta_pp", "neg_area_pct"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
