"""Aggregate the 500 m regional stacks onto the fixed 1 km lattice.

Outputs (all on the 2160 x 2880 CHELSA grid):

  1km_npp.tif         22 bands  int16  NPP DN (x0.0001 kg C m-2 yr-1), area-weighted mean
  1km_nppcov.tif      22 bands  uint8  % of valid NPP pixels inside valid land cover
  1km_nppcov_forest   22 bands  uint8  % of valid NPP pixels inside forest (IGBP 1-5)
  1km_forest_frac.tif 22 bands  uint8  % forest (IGBP 1-5) of valid land cover
  1km_f2/f4/f5.tif    22 bands  uint8  % of the 1 km cell occupied by EBF/DBF/MF
  1km_burn_frac.tif   22 bands  uint8  % of the cell with BurnDate > 0
  1km_static.tif      12 bands  float32 area-weighted mean terrain and soil
  1km_country.tif      1 band   int16  dominant GAUL country code
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gridkit as gk  # noqa: E402

RUN = gk.RUN
GEE = RUN / "11_gee"
OUT = RUN / "03_grids" / "grid1k"
YEARS = list(range(2001, 2023))
NPP_SCALE = 0.0001

PROFILE = dict(driver="GTiff", width=gk.GRID1K["width"], height=gk.GRID1K["height"],
               crs="EPSG:4326", transform=Affine(*gk.GRID1K["transform"]),
               compress="deflate", tiled=True, blockxsize=256, blockysize=256,
               BIGTIFF="IF_SAFER")


def open_stack(name: str) -> rasterio.DatasetReader:
    return rasterio.open(GEE / f"{name}_500m.tif")


def pct(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.nan_to_num(x, nan=0.0) * 100.0), 0, 100).astype(np.uint8)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print("building 500 m -> 1 km overlap", flush=True)
    ov = gk.Overlap.build()
    ov._prepare()
    print(f"overlap entries {len(ov._flat[0]):,} in {time.time()-t_start:.1f}s", flush=True)

    npp = open_stack("npp")
    lc = open_stack("lc")
    burn = open_stack("burn")
    static = open_stack("static")
    country_path = GEE / "country_500m.tif"
    country = rasterio.open(country_path) if country_path.exists() else None

    bands_npp, bands_cov, bands_covf = [], [], []
    bands_forest, bands_f2, bands_f4, bands_f5, bands_burn = [], [], [], [], []

    for k, year in enumerate(YEARS, start=1):
        t0 = time.time()
        npp_dn = npp.read(k).astype(np.float64)
        npp_valid = npp_dn > 0
        lc_year = lc.read(k).astype(np.int16)
        land = (lc_year > 0) & (lc_year != 255)
        forest = np.isin(lc_year, [1, 2, 3, 4, 5]) & land
        burn_year = burn.read(k).astype(np.uint16)
        burn_mask = (burn_year > 0) & (burn_year != gk.NODATA["burn"])

        mean_npp, _ = ov.aggregate(npp_dn, npp_valid)
        cov_all, _ = ov.aggregate(npp_valid.astype(np.float64), land)
        cov_for, _ = ov.aggregate(npp_valid.astype(np.float64), forest)
        forest_frac, _ = ov.aggregate(forest.astype(np.float64), land)
        f2, _ = ov.aggregate((lc_year == 2).astype(np.float64), land)
        f4, _ = ov.aggregate((lc_year == 4).astype(np.float64), land)
        f5, _ = ov.aggregate((lc_year == 5).astype(np.float64), land)
        burn_frac, _ = ov.aggregate(burn_mask.astype(np.float64), land)

        bands_npp.append(np.clip(np.round(np.nan_to_num(mean_npp, nan=0.0)), 0, 65535).astype(np.uint16))
        bands_cov.append(pct(cov_all))
        bands_covf.append(pct(cov_for))
        bands_forest.append(pct(forest_frac))
        bands_f2.append(pct(f2))
        bands_f4.append(pct(f4))
        bands_f5.append(pct(f5))
        bands_burn.append(pct(burn_frac))
        print(f"{year}: aggregated in {time.time()-t0:.1f}s", flush=True)

    def write(name: str, bands: list[np.ndarray], dtype: str, nodata, descriptions: list[str]):
        path = OUT / name
        prof = dict(PROFILE, count=len(bands), dtype=dtype, nodata=nodata)
        tmp = path.with_suffix(".part")
        with rasterio.open(tmp, "w", **prof) as dst:
            for i, (arr, desc) in enumerate(zip(bands, descriptions), start=1):
                dst.write(arr.astype(dtype), i)
                dst.set_band_description(i, desc)
            dst.update_tags(aggregation="area-weighted spherical overlap of 500 m cells",
                            source=str(GEE))
        tmp.replace(path)
        print(f"wrote {path.name} ({len(bands)} bands, {path.stat().st_size/1024**2:.1f} MB)", flush=True)

    write("1km_npp.tif", bands_npp, "uint16", 0, [f"Npp_{y}" for y in YEARS])
    write("1km_nppcov.tif", bands_cov, "uint8", 0, [f"NppCov_{y}" for y in YEARS])
    write("1km_nppcov_forest.tif", bands_covf, "uint8", 0, [f"NppCovForest_{y}" for y in YEARS])
    write("1km_forest_frac.tif", bands_forest, "uint8", 0, [f"ForestFrac_{y}" for y in YEARS])
    write("1km_f2.tif", bands_f2, "uint8", 0, [f"EBF_fraction_{y}" for y in YEARS])
    write("1km_f4.tif", bands_f4, "uint8", 0, [f"DBF_fraction_{y}" for y in YEARS])
    write("1km_f5.tif", bands_f5, "uint8", 0, [f"MF_fraction_{y}" for y in YEARS])
    write("1km_burn_frac.tif", bands_burn, "uint8", 0, [f"BurnFrac_{y}" for y in YEARS])

    # static layers: area-weighted mean
    stat_bands, stat_names = [], []
    with rasterio.open(GEE / "static_500m.tif") as ds:
        names = [ds.descriptions[i] or f"b{i+1}" for i in range(ds.count)]
        for i in range(1, ds.count + 1):
            arr = ds.read(i).astype(np.float64)
            valid = np.isfinite(arr) & (arr != gk.NODATA["static"])
            mean, _ = ov.aggregate(arr, valid)
            stat_bands.append(np.nan_to_num(mean, nan=gk.NODATA["static"]).astype(np.float32))
            stat_names.append(names[i - 1])
    write("1km_static.tif", stat_bands, "float32", gk.NODATA["static"], stat_names)

    # country: rasterise the GADM level-0 polygons onto the 1 km grid directly
    import geopandas as gpd
    from rasterio.features import rasterize
    gadm_dir = gk.RUN.parent / "03_raw_downloads" / "boundaries"
    countries = ["BGD", "CHN", "IND", "KHM", "LAO", "MMR", "THA", "VNM"]
    shapes, labels = [], []
    for i, iso in enumerate(countries, start=1):
        path_g = gadm_dir / f"gadm41_{iso}_0.json"
        if not path_g.exists():
            continue
        g = gpd.read_file(path_g)
        shapes.extend((geom, i) for geom in g.geometry if geom is not None)
        labels.append(iso)
    if shapes:
        adm = rasterize(shapes, out_shape=(gk.GRID1K["height"], gk.GRID1K["width"]),
                        transform=Affine(*gk.GRID1K["transform"]), fill=0, dtype="int16")
        write("1km_country.tif", [adm], "int16", 0, ["country"])
        (OUT / "country_codes.json").write_text(
            json.dumps({i: iso for i, iso in enumerate(countries, start=1)}, indent=2),
            encoding="utf-8")

    meta = {"years": YEARS, "npp_scale": NPP_SCALE, "grid": gk.GRID1K,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (OUT / "grid1k_stack_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {(time.time()-t_start)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
