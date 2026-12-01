import csv
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import rasterize
import geopandas as gpd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MASKS = ROOT / "history/data/data/Forest_area"
sources = [
    ("SF", "stable_forest/StableForest_future585.shp"),
    ("DF", "degraded_forest/DegradedForest_future585.shp"),
    ("NF", "new_forest/NewForest_future585.shp"),
]

with rasterio.open(ROOT / "revision_2026/v9_work/regional/legacy_forest_rri_and_deltas.tif") as d:
    baseline = d.read(1)
    domain = (baseline != d.nodata) & np.isfinite(baseline)
    assert domain.sum() == 1044231
    flags = np.zeros(d.shape, dtype=np.uint8)
    for i, (_, file) in enumerate(sources):
        layer = gpd.read_file(MASKS / file).to_crs(d.crs)
        shapes = [(geometry, 1 << i) for geometry in layer.geometry
                  if geometry is not None and not geometry.is_empty]
        flags |= rasterize(shapes, out_shape=d.shape, transform=d.transform, dtype="uint8")
    lat0 = d.transform.f + d.transform.e * np.arange(d.height)
    lat1 = lat0 + d.transform.e
    area = 6371.0088 ** 2 * np.deg2rad(abs(d.transform.a)) * np.abs(
        np.sin(np.deg2rad(lat0)) - np.sin(np.deg2rad(lat1))
    )
    assert abs(np.sum(area[np.nonzero(domain)[0]]) - 839918.68578) < 2
    records = []
    names = ["baseline", "2060_ssp126", "2060_ssp370", "2060_ssp585",
             "2100_ssp126", "2100_ssp370", "2100_ssp585"]
    for label, mask in [
        ("SF", flags == 1), ("DF", flags == 2), ("NF", flags == 4),
        ("overlap", np.isin(flags, [3, 5, 6, 7])), ("unclassified", flags == 0),
    ]:
        selected = domain & mask
        weights = area[np.nonzero(selected)[0]]
        baseline_mean = np.mean(baseline[selected], dtype="float64")
        for j, name in enumerate(names):
            value = d.read(j + 1)[selected]
            delta = d.read(j + 7)[selected] if j else np.zeros_like(value)
            assert np.all(value != d.nodata) and np.all(delta != d.nodata)
            records.append(dict(group=label, world=name, cells=len(weights),
                                area_km2=weights.sum(), rri_pct=np.mean(value, dtype="float64"),
                                delta_pp=np.mean(value, dtype="float64") - baseline_mean,
                                decline_area_pct=(100 * weights[delta < 0].sum() / weights.sum())))
with (HERE / "legacy_transition_rri_v11.csv").open("w", newline="", encoding="utf-8-sig") as out:
    writer = csv.DictWriter(out, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

sev = {}
with (HERE / "fire_severity.csv").open(encoding="utf-8-sig") as file:
    for row in csv.DictReader(file):
        sev.setdefault(row["cohort"], []).append(float(row["dnbr"]))
for cohort, values in sev.items():
    d = np.array(values)
    valid = d > 0.1
    low = valid & (d < 0.27)
    high = d > 0.66
    print(cohort, len(d), valid.sum(), low.sum(), high.sum(),
          100 * valid.mean(), 100 * low.sum() / valid.sum())
