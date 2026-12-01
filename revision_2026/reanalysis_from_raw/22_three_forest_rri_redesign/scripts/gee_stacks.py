"""Export the fixed regional stacks used by both the 500 m and 1 km routes.

Products land on the fixed 500 m EPSG:4326 grid that covers the GMS boundary
(see grid_specs.json).  Each product is a multi-band GeoTIFF written tile by
tile from Earth Engine ``getDownloadURL`` responses, so a failed tile only
costs that tile.

    python gee_stacks.py --products npp,nppqc,lc,burn,static --workers 5
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

import ee  # noqa: E402
import rasterio  # noqa: E402
from rasterio.transform import Affine  # noqa: E402
from rasterio.windows import Window  # noqa: E402

RUN = Path(__file__).resolve().parents[1]
CACHE = RUN / "11_gee" / "tiles"
OUT = RUN / "11_gee"

PROJECT = os.environ.get("GMS_EE_PROJECT")
NODATA = {"npp": 0, "nppqc": 255, "lc": 255, "burn": 65535, "static": -9999.0,
          "country": 0}

# Fixed 500 m analysis grid (p0_run_manifest native grid shifted by its cell offset).
GRID = {
    "crs": "EPSG:4326",
    "transform": [0.0044915764, 0.0, 92.1710182657, 0.0, -0.0044915764, 29.2537023909],
    "width": 3852,
    "height": 5263,
}
GRID_AFFINE = Affine(*GRID["transform"])

YEARS_NPP = list(range(2001, 2023))
YEARS_LC = list(range(2001, 2023))
YEARS_BURN = list(range(2001, 2023))

STATIC_ASSETS = [
    ("elev", None, "b1"),
    ("slope", None, "b1"),
    ("tri", None, "b1"),
    ("aspect", None, "b1"),
    ("dtb", None, "b1"),
    ("ph", None, "b1"),
    ("cfvo", None, "b1"),
    ("sand", None, "b1"),
    ("silt", None, "b1"),
    ("tn", None, "b1"),
    ("clay", None, "b1"),
    ("soc", None, "b1"),
]


def configured_static_assets():
    path = os.environ.get("GMS_STATIC_ASSET_CONFIG")
    if not path:
        raise SystemExit("Set GMS_STATIC_ASSET_CONFIG to the predictor-to-asset JSON file.")
    mapping = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(name, mapping[name], band) for name, _, band in STATIC_ASSETS]


def build_image(product: str) -> ee.Image:
    if product == "npp":
        # MOD17 NPP is stored as uint16 DN with scale 0.0001 kg C m-2 yr-1; keep
        # the DN here and apply the scale once, locally.
        bands = [
            ee.Image(f"MODIS/061/MOD17A3HGF/{y}_01_01").select("Npp")
            .unmask(0).toUint16().rename(f"Npp_{y}")
            for y in YEARS_NPP
        ]
        return ee.Image.cat(bands)
    if product == "nppqc":
        bands = [
            ee.Image(f"MODIS/061/MOD17A3HGF/{y}_01_01").select("Npp_QC")
            .unmask(255).toByte().rename(f"NppQC_{y}")
            for y in YEARS_NPP
        ]
        return ee.Image.cat(bands)
    if product == "lc":
        bands = [
            ee.Image(f"MODIS/061/MCD12Q1/{y}_01_01").select("LC_Type1")
            .unmask(255).toByte().rename(f"LC_{y}")
            for y in YEARS_LC
        ]
        return ee.Image.cat(bands)
    if product == "burn":
        bands = []
        for y in YEARS_BURN:
            col = (ee.ImageCollection("MODIS/061/MCD64A1")
                   .filterDate(f"{y}-01-01", f"{y+1}-01-01").select("BurnDate"))
            annual = col.max().unmask(0).toUint16().rename(f"BurnDate_{y}")
            bands.append(annual)
        return ee.Image.cat(bands)
    if product == "country":
        adm = ee.Image("FAO/GAUL/2015/level0").select("ADM0_CODE")
        return adm.unmask(0).toInt16().rename("country")

    if product == "static":
        bands = [
            ee.Image(asset).select(band).toFloat().rename(name)
            for name, asset, band in configured_static_assets()
        ]
        return ee.Image.cat(bands)
    raise ValueError(product)


def product_bands(product: str) -> list[str]:
    if product == "npp":
        return [f"Npp_{y}" for y in YEARS_NPP]
    if product == "nppqc":
        return [f"NppQC_{y}" for y in YEARS_NPP]
    if product == "lc":
        return [f"LC_{y}" for y in YEARS_LC]
    if product == "burn":
        return [f"BurnDate_{y}" for y in YEARS_BURN]
    if product == "country":
        adm = ee.Image("FAO/GAUL/2015/level0").select("ADM0_CODE")
        return adm.unmask(0).toInt16().rename("country")

    if product == "static":
        return [n for n, _, _ in configured_static_assets()]
    if product == "country":
        return ["country"]
    raise ValueError(product)


def tile_grid(size: int) -> list[tuple[int, int, int, int]]:
    tiles = []
    for row in range(0, GRID["height"], size):
        for col in range(0, GRID["width"], size):
            tiles.append((col, row, min(col + size, GRID["width"]),
                          min(row + size, GRID["height"])))
    return tiles


def tile_path(product: str, tile) -> Path:
    return CACHE / product / ("_".join(str(v) for v in tile) + ".tif")


def fetch_tile(product: str, image: ee.Image, tile, session, nbands: int) -> tuple:
    path = tile_path(product, tile)
    if path.exists() and path.stat().st_size > 1000:
        return tile, path
    col, row, right, bottom = tile
    height, width = bottom - row, right - col
    transform = GRID_AFFINE * Affine.translation(col, row)
    params = {
        "crs": GRID["crs"], "crs_transform": list(transform)[:6],
        "dimensions": [width, height], "format": "GEO_TIFF",
    }
    problem = None
    for attempt in range(4):
        try:
            response = session.get(image.getDownloadURL(params), timeout=(30, 300))
            if not response.ok:
                raise IOError(f"HTTP {response.status_code}: {response.text[:200]}")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(response.content)
            with rasterio.open(tmp) as ds:
                if ds.count != nbands:
                    raise IOError(f"wrong band count {ds.count} != {nbands}")
                if (ds.width, ds.height) != (width, height):
                    raise IOError(f"wrong shape {ds.width}x{ds.height}")
            tmp.replace(path)
            return tile, path
        except Exception as exc:  # noqa: BLE001
            problem = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"tile {tile} failed: {problem}")


def mosaic(product: str, bands: list[str], dtype: str, nodata) -> Path:
    out = OUT / f"{product}_500m.tif"
    prof = dict(driver="GTiff", width=GRID["width"], height=GRID["height"], count=len(bands),
                dtype=dtype, crs=GRID["crs"], transform=GRID_AFFINE, nodata=nodata,
                compress="deflate", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
    tmp = out.with_suffix(".part")
    with rasterio.open(tmp, "w", **prof) as dst:
        for k, band in enumerate(bands, start=1):
            dst.set_band_description(k, band)
        fill = np.full((1, 512, 512), nodata, dtype=dtype)
        for _, block in dst.block_windows(1):
            dst.write(np.full((len(bands), int(block.height), int(block.width)), nodata, dtype=dtype),
                      window=block)
        files = sorted((CACHE / product).glob("*.tif"))
        done = 0
        for f in files:
            col, row, right, bottom = [int(v) for v in f.stem.split("_")]
            with rasterio.open(f) as src:
                ds = src.read()
            if ds.dtype.kind == "f":
                ds = np.where(np.isfinite(ds), ds, nodata).astype(dtype)
            if ds.shape[0] != len(bands):
                raise ValueError(f"{f}: {ds.shape[0]} bands != {len(bands)}")
            dst.write(ds, window=Window(col, row, right - col, bottom - row))
            done += 1
        print(f"{product}: wrote {done} tiles", flush=True)
    tmp.replace(out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", default="npp,nppqc,lc,burn,static")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    if not PROJECT:
        raise SystemExit("Set GMS_EE_PROJECT to an authorized Earth Engine project.")
    ee.Initialize(project=PROJECT)
    ee.data.setDeadline(600000)
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    failed_products: list[str] = []
    for product in args.products.split(","):
        bands = product_bands(product)
        dtype = {"npp": "uint16", "nppqc": "uint8", "lc": "uint8",
                 "burn": "uint16", "static": "float32", "country": "int16"}[product]
        (CACHE / product).mkdir(parents=True, exist_ok=True)
        if not args.skip_download:
            image = build_image(product)
            tiles = tile_grid(args.tile)
            missing = [t for t in tiles if not tile_path(product, t).exists()]
            print(f"{product}: {len(tiles)} tiles, {len(missing)} missing", flush=True)
            session = requests.Session()
            ok = 0
            with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(fetch_tile, product, image, t, session, len(bands)): t for t in missing}
                for fut in cf.as_completed(futs):
                    tile = futs[fut]
                    try:
                        fut.result()
                        ok += 1
                    except Exception as exc:  # noqa: BLE001
                        print(f"FAIL {product} {tile}: {exc}", flush=True)
                    if ok % 10 == 0:
                        print(f"  {product}: {ok}/{len(missing)}", flush=True)
        have = len(list((CACHE / product).glob("*.tif")))
        expect = len(tile_grid(args.tile))
        if have != expect:
            print(f"{product}: INCOMPLETE {have}/{expect} tiles, skipping mosaic", flush=True)
            failed_products.append(product)
            continue
        path = mosaic(product, bands, dtype, NODATA[product])
        print(f"{product}: {path} {path.stat().st_size/1024**3:.2f} GB", flush=True)
    if failed_products:
        print("incomplete products: " + ",".join(failed_products), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
