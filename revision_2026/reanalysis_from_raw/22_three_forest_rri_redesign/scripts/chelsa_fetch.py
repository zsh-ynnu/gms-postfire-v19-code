"""Robust windowed reader for the official CHELSA v2.1 GeoTIFF archives.

GDAL's /vsicurl path truncates the multi-strip HTTP ranges that these files need
(every row is its own deflate/predictor-2 strip), so this module parses the TIFF
directory itself and fetches only the row strips that intersect the study
window.  Every network read is a small, verifiable byte range.

Commands
--------
  probe URL                      print the TIFF layout and georeferencing
  window URL OUT.tif --bbox ...  write the study-window GeoTIFF
  build-sources                  write 01_climate/climate_sources.csv
  fetch-sources [--workers N]    download every source window
  build-stacks                   write the 30 per-GCM stacks + 6 ensemble means
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import struct
import sys
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests

# ---------------------------------------------------------------- constants --
BASE_URL = "https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies"
PERIOD_BASELINE = "1981-2010"
PERIODS_FUTURE = ("2041-2070", "2071-2100")
GCMS = ("GFDL-ESM4", "IPSL-CM6A-LR", "MPI-ESM1-2-HR", "MRI-ESM2-0", "UKESM1-0-LL")
SSPS = ("ssp126", "ssp370", "ssp585")
BIOS = ("bio1", "bio2", "bio4", "bio5", "bio6", "bio7", "bio8", "bio9", "bio10",
        "bio11", "bio12", "bio13", "bio14", "bio15", "bio16", "bio17", "bio18",
        "bio19")

# CHELSA v2.1 integer storage: one decimal place for every variable, unsigned
# 16-bit, with 65535 as the no-data code.
SCALE = 0.1
NODATA_RAW = 65535
NODATA = float("nan")
ABSOLUTE_TEMPERATURES = {"bio1", "bio5", "bio6", "bio8", "bio9", "bio10", "bio11"}

# Study window (GMS); snapped to the CHELSA global grid below.
WIN_LON = (92.0, 110.0)
WIN_LAT = (5.0, 29.0)

TAGS = {
    256: "width", 257: "height", 258: "bits", 259: "compression", 262: "photo",
    273: "strip_offsets", 277: "samples", 278: "rows_per_strip", 279: "strip_counts",
    284: "planar", 317: "predictor", 339: "sample_format",
    322: "tile_width", 323: "tile_height", 324: "tile_offsets", 325: "tile_counts",
    33550: "pixel_scale", 33922: "tiepoint", 34735: "geo_keys",
}
TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
TYPE_FMT = {1: "B", 3: "H", 4: "I", 5: "II", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d"}

RETRIES = 6
TIMEOUT = (30, 180)

_threads = threading.local()


def session() -> requests.Session:
    """One keep-alive session per thread (reused across range requests)."""
    sess = getattr(_threads, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "rri-grid/1.0"})
        _threads.session = sess
    return sess


# ---------------------------------------------------------------- transport --
def http_range(url: str, start: int, end: int, sess: requests.Session | None = None) -> bytes:
    """Fetch the inclusive byte range [start, end] with retries."""
    sess = sess or session()
    last = None
    for attempt in range(RETRIES):
        try:
            r = sess.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=TIMEOUT)
            if r.status_code not in (200, 206):
                raise IOError(f"HTTP {r.status_code} for bytes {start}-{end}")
            body = r.content
            want = end - start + 1
            if len(body) != want:
                # Some mirrors answer 200 with the whole file; slice locally.
                if r.status_code == 200 and len(body) > want:
                    return body[start:end + 1]
                raise IOError(f"short read {len(body)} != {want} at {start}-{end}")
            return body
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise IOError(f"range {start}-{end} failed after {RETRIES} tries: {last}")


@dataclass
class TiffLayout:
    url: str
    width: int
    height: int
    bits: int
    compression: int
    predictor: int
    rows_per_strip: int
    strip_offsets: np.ndarray
    strip_counts: np.ndarray
    pixel_scale: tuple
    tiepoint: tuple
    sample_format: int

    @property
    def dtype(self) -> np.dtype:
        kind = {1: "u", 2: "i", 3: "f"}.get(self.sample_format, "u")
        return np.dtype(f"{kind}{self.bits // 8}")

    @property
    def transform(self):
        sx, sy, _ = self.pixel_scale
        i, j, _, x, y, _ = self.tiepoint
        left = x - i * sx
        top = y + j * sy
        return (sx, left, sy, top)

    def row_of_lat(self, lat: float) -> float:
        sx, left, sy, top = self.transform
        return (top - lat) / sy

    def col_of_lon(self, lon: float) -> float:
        sx, left, sy, top = self.transform
        return (lon - left) / sx


def _parse_tag(buf: bytes, endian: str, tag: int, typ: int, count: int, value_bytes: bytes,
               header_fetch) -> np.ndarray:
    size = TYPE_SIZE[typ] * count
    if size <= 4:
        raw = value_bytes[:size]
    else:
        offset = struct.unpack(endian + "I", value_bytes[:4])[0]
        raw = header_fetch(offset, offset + size - 1)
    if typ in (2, 7):
        return np.frombuffer(raw, dtype=np.uint8)[:count]
    fmt = TYPE_FMT[typ]
    if typ == 5:
        vals = struct.unpack(endian + fmt * count, raw[: 8 * count])
        return np.array([v[0] / v[1] if v[1] else math.nan for v in vals])
    return np.array(struct.unpack(endian + fmt * count, raw[: TYPE_SIZE[typ] * count]))


def _sc(v) -> int:
    a = np.asarray(v).ravel()
    return int(a[0])


def read_layout(url: str) -> TiffLayout:
    head = http_range(url, 0, 65535)
    endian = "<" if head[:2] == b"II" else ">"
    magic = struct.unpack(endian + "H", head[2:4])[0]
    if magic != 42:
        raise ValueError(f"unexpected TIFF magic {magic} for {url}")
    ifd = struct.unpack(endian + "I", head[4:8])[0]
    if ifd + 2 > len(head):
        head = http_range(url, 0, max(65535, ifd + 4096))
    n = struct.unpack(endian + "H", head[ifd: ifd + 2])[0]

    def header_fetch(a: int, b: int) -> bytes:
        if a >= 0 and b < len(head):
            return head[a: b + 1]
        return http_range(url, a, b)

    entries = {}
    for k in range(n):
        pos = ifd + 2 + 12 * k
        tag, typ, count = struct.unpack(endian + "HHI", head[pos: pos + 8])
        vb = head[pos + 8: pos + 12]
        if tag in TAGS:
            entries[TAGS[tag]] = _parse_tag(head, endian, tag, typ, count, vb, header_fetch)

    if "strip_offsets" not in entries:
        raise ValueError("tiled CHELSA file (no strip offsets); not expected")

    scale = entries.get("pixel_scale", np.array([1 / 120, 1 / 120, 0.0]))
    tie = entries.get("tiepoint", np.array([0.0, 0.0, 0.0, -180.0, 90.0, 0.0]))
    return TiffLayout(
        url=url,
        width=_sc(entries["width"]), height=_sc(entries["height"]),
        bits=_sc(entries["bits"]),
        compression=_sc(entries["compression"]), predictor=_sc(entries.get("predictor", [1])),
        rows_per_strip=_sc(entries["rows_per_strip"]),
        strip_offsets=entries["strip_offsets"].astype(np.int64),
        strip_counts=entries["strip_counts"].astype(np.int64),
        pixel_scale=tuple(float(v) for v in np.asarray(scale).ravel()[:3]),
        tiepoint=tuple(float(v) for v in np.asarray(tie).ravel()[:6]),
        sample_format=_sc(entries.get("sample_format", [1])),
    )


def _decode(raw: bytes, rows: int, width: int, layout: TiffLayout) -> np.ndarray:
    if layout.compression == 8:
        data = zlib.decompress(raw)
    elif layout.compression == 1:
        data = raw
    else:
        raise ValueError(f"unsupported compression {layout.compression}")
    arr = np.frombuffer(data, dtype=layout.dtype).reshape(rows, width)
    if layout.predictor == 2:
        # Horizontal differencing on the storage integer type (wraps modulo 2**bits).
        out = np.cumsum(arr.astype(np.int64), axis=1, dtype=np.int64)
        arr = out.astype(arr.dtype)
    elif layout.predictor not in (1,):
        raise ValueError(f"unsupported predictor {layout.predictor}")
    return arr


def physical(raw: np.ndarray, variable: str) -> np.ndarray:
    """Convert CHELSA v2.1 integer storage to physical units.

    Temperature bioclims are stored in tenths of kelvin, precipitation in tenths
    of a millimetre.  65535 is the no-data code in both families.
    """
    val = raw.astype(np.float32) * 0.1
    # CHELSA v2.1 stores absolute temperatures in tenths of kelvin, but the
    # range/seasonality variables (bio2, bio4, bio7) are already in tenths of a
    # degree and precipitation is in tenths of a millimetre.
    if variable in ABSOLUTE_TEMPERATURES:
        val = val - 273.15
    val[raw == NODATA_RAW] = np.nan
    return val


def window_indices(layout: TiffLayout, lon: tuple, lat: tuple) -> tuple[int, int, int, int]:
    """Snap the study window to whole CHELSA cells and verify the alignment."""
    sx, left, sy, top = layout.transform
    f = [layout.col_of_lon(lon[0]), layout.col_of_lon(lon[1]),
         layout.row_of_lat(lat[1]), layout.row_of_lat(lat[0])]
    idx = [int(round(v)) for v in f]
    for name, v, i in zip(("c0", "c1", "r0", "r1"), f, idx):
        if abs(v - i) > 0.25:
            raise ValueError(f"{name} not on the CHELSA cell grid: {v}")
    c0, c1, r0, r1 = idx
    if not (0 <= c0 < c1 <= layout.width and 0 <= r0 < r1 <= layout.height):
        raise ValueError(f"window outside the raster: {idx}")
    return c0, c1, r0, r1


def read_window(url: str, layout: TiffLayout, lon: tuple, lat: tuple,
                variable: str = "bio1") -> tuple[np.ndarray, tuple]:
    """Read the sub-window covering [lon]x[lat] as (physical float32 array, transform)."""
    sx, left, sy, top = layout.transform
    c0, c1, r0, r1 = window_indices(layout, lon, lat)

    rps = layout.rows_per_strip
    strips = list(range(r0 // rps, (r1 - 1) // rps + 1))
    out = np.full((r1 - r0, c1 - c0), NODATA_RAW, dtype=layout.dtype)

    # Group strips by absolute byte span.  The strips are not stored in row
    # order and may carry padding, so always work on byte offsets.
    ordered = sorted(strips, key=lambda s: int(layout.strip_offsets[s]))
    groups: list[list[int]] = []
    cur: list[int] = []
    cur_end = 0
    for s in ordered:
        s_end = int(layout.strip_offsets[s] + layout.strip_counts[s])
        if cur and s_end - int(layout.strip_offsets[cur[0]]) > 512 * 1024:
            groups.append(cur)
            cur = []
        cur.append(s)
        cur_end = max(cur_end, s_end)
    if cur:
        groups.append(cur)

    def fetch(group):
        base = int(layout.strip_offsets[group[0]])
        end = max(int(layout.strip_offsets[s] + layout.strip_counts[s]) for s in group) - 1
        return base, http_range(url, base, end)

    with cf.ThreadPoolExecutor(max_workers=min(8, max(1, len(groups)))) as pool:
        blobs = list(pool.map(fetch, groups))

    for group, (base, blob) in zip(groups, blobs):
        for s in group:
            off = int(layout.strip_offsets[s]) - base
            cnt = int(layout.strip_counts[s])
            raw = blob[off: off + cnt]
            nrows = min(rps, layout.height - s * rps)
            arr = _decode(raw, nrows, layout.width, layout)
            g0 = s * rps
            g1 = min(g0 + nrows, r1)
            if g1 <= r0:
                continue
            lo = max(g0, r0)
            out[lo - r0: g1 - r0, :] = arr[lo - g0: g1 - g0, c0:c1]

    data = physical(out, variable)
    transform = (sx, 0.0, left + c0 * sx, 0.0, -sy, top - r0 * sy)
    return data, transform


def write_window(path: Path, data: np.ndarray, transform: tuple) -> None:
    import rasterio
    from rasterio.transform import Affine

    path.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                dtype="float32", crs="EPSG:4326", nodata=float("nan"),
                compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
    prof["transform"] = Affine(*transform)
    tmp = path.with_suffix(".part")
    with rasterio.open(tmp, "w", **prof) as dst:
        dst.write(data, 1)
    tmp.replace(path)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------ source tables --
def layer_url(period: str, variable: str, gcm: str | None = None, ssp: str | None = None) -> str:
    if gcm is None:
        return f"{BASE_URL}/{period}/bio/CHELSA_{variable}_{period}_V.2.1.tif"
    return (f"{BASE_URL}/{period}/{gcm}/{ssp}/bio/"
            f"CHELSA_{variable}_{period}_{gcm.lower()}_{ssp}_V.2.1.tif")


def source_rows() -> list[dict]:
    rows = []
    for v in BIOS:
        rows.append(dict(layer_id=f"baseline__{v}", world="baseline", period=PERIOD_BASELINE,
                         gcm="none", ssp="none", variable=v, url=layer_url(PERIOD_BASELINE, v)))
    for period in PERIODS_FUTURE:
        tag = "2060" if period == "2041-2070" else "2100"
        for gcm in GCMS:
            for ssp in SSPS:
                world = f"{tag}_{gcm}__{ssp}"
                for v in BIOS:
                    rows.append(dict(layer_id=f"{world}__{v}", world=world, period=period,
                                     gcm=gcm, ssp=ssp, variable=v,
                                     url=layer_url(period, v, gcm, ssp)))
    return rows


# ------------------------------------------------------------------ commands --
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe")
    p.add_argument("url")

    p = sub.add_parser("window")
    p.add_argument("url")
    p.add_argument("out")
    p.add_argument("--bbox", default="92,110,5,29")

    p = sub.add_parser("build-sources")
    p.add_argument("--root", required=True)

    p = sub.add_parser("fetch-sources")
    p.add_argument("--root", required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)

    p = sub.add_parser("build-stacks")
    p.add_argument("--root", required=True)

    args = ap.parse_args(argv)
    root = Path(args.root) if getattr(args, "root", None) else None

    if args.cmd == "probe":
        lay = read_layout(args.url)
        print(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                          for k, v in lay.__dict__.items() if k != "url"}, indent=2, default=float))
        print("transform", lay.transform, "dtype", lay.dtype)
        return 0

    if args.cmd == "window":
        lon = (float(args.bbox.split(",")[0]), float(args.bbox.split(",")[1]))
        lat = (float(args.bbox.split(",")[2]), float(args.bbox.split(",")[3]))
        lay = read_layout(args.url)
        variable = args.url.rsplit("/", 1)[-1].split("_")[1]
        data, tr = read_window(args.url, lay, lon, lat, variable)
        write_window(Path(args.out), data.astype(np.float32), tr)
        print(f"wrote {args.out} {data.shape} mean={np.nanmean(data):.3f}")
        return 0

    if args.cmd == "build-sources":
        import pandas as pd
        rows = source_rows()
        df = pd.DataFrame(rows)
        df["out_file"] = [f"{r['world']}/{r['variable']}.tif" for r in rows]
        out = root / "01_climate" / "climate_sources.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"wrote {len(df)} source rows -> {out}")
        print(df.groupby("world").size().to_string())
        return 0

    if args.cmd == "fetch-sources":
        import pandas as pd
        df = pd.read_csv(root / "01_climate" / "climate_sources.csv")
        todo = []
        for rec in df.itertuples():
            path = root / "01_climate" / "windows" / rec.out_file
            if path.exists() and path.stat().st_size > 200_000:
                continue
            todo.append((rec.url, path, rec.layer_id))
        if args.limit:
            todo = todo[: args.limit]
        print(f"{len(todo)} windows to fetch ({len(df) - len(todo)} already present)", flush=True)
        done = 0
        failed = []
        log = root / "01_climate" / "fetch_log.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)

        def work(item):
            url, path, lid = item
            t0 = time.time()
            try:
                lay = read_layout(url)
                data, tr = read_window(url, lay, WIN_LON, WIN_LAT, lid.split("__")[-1])
                write_window(path, data, tr)
                rec = dict(layer_id=lid, url=url, path=str(path), shape=list(data.shape),
                           vmin=float(np.nanmin(data)), vmax=float(np.nanmax(data)),
                           valid=int(np.isfinite(data).sum()), seconds=round(time.time() - t0, 1),
                           sha256=sha256(path), bytes=path.stat().st_size, status="ok")
            except Exception as exc:  # noqa: BLE001
                rec = dict(layer_id=lid, url=url, path=str(path), status="fail",
                           error=f"{type(exc).__name__}: {exc}", seconds=round(time.time() - t0, 1))
            return rec

        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool, open(log, "a", encoding="utf-8") as fh:
            futs = {pool.submit(work, item): item for item in todo}
            for fut in cf.as_completed(futs):
                rec = fut.result()
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done += 1
                if rec["status"] != "ok":
                    failed.append(rec)
                    print(f"FAIL {rec['layer_id']}: {rec['error'][:120]}", flush=True)
                elif done % 10 == 0 or done == len(todo):
                    print(f"[{done}/{len(todo)}] {rec['layer_id']} {rec['seconds']}s "
                          f"{rec['vmin']:.2f}..{rec['vmax']:.2f}", flush=True)
        print(f"finished: {len(todo) - len(failed)} ok, {len(failed)} failed", flush=True)
        return 0 if not failed else 1

    if args.cmd == "build-stacks":
        import pandas as pd
        import rasterio
        df = pd.read_csv(root / "01_climate" / "climate_sources.csv")
        win = root / "01_climate" / "windows"
        stacks = root / "01_climate" / "stacks"
        stacks.mkdir(parents=True, exist_ok=True)

        def stack(world: str, out_path: Path, summary: dict) -> bool:
            files = [win / w / f"{v}.tif" for w in [world] for v in BIOS]
            files = [win / world / f"{v}.tif" for v in BIOS]
            if not all(f.exists() for f in files):
                summary[world] = "missing"
                return False
            with rasterio.open(files[0]) as ds0:
                prof = ds0.profile.copy()
                shape = (ds0.height, ds0.width)
                transform = ds0.transform
                crs = ds0.crs
            prof.update(count=len(BIOS), compress="deflate", predictor=3, tiled=True,
                        blockxsize=256, blockysize=256, dtype="float32", nodata=float(NODATA))
            tmp = out_path.with_suffix(".part")
            with rasterio.open(tmp, "w", **prof) as dst:
                for k, v in enumerate(BIOS, start=1):
                    with rasterio.open(win / world / f"{v}.tif") as src:
                        dst.write(src.read(1), k)
                    dst.set_band_description(k, v)
                dst.update_tags(variables=",".join(BIOS), world=world)
            tmp.replace(out_path)
            summary[world] = f"ok {shape[1]}x{shape[0]}x{len(BIOS)}"
            return True

        summary: dict[str, str] = {}
        base = stacks / "baseline_18.tif"
        stack("baseline", base, summary)
        for period in PERIODS_FUTURE:
            tag = "2060" if period == "2041-2070" else "2100"
            for ssp in SSPS:
                worlds = [f"{tag}_{g}__{ssp}" for g in GCMS]
                first = stacks / f"{tag}_{ssp}_18.tif"
                ok = True
                arrays = []
                for world in worlds:
                    files = [win / world / f"{v}.tif" for v in BIOS]
                    if not all(f.exists() for f in files):
                        ok = False
                        break
                if not ok:
                    summary[f"{tag}_{ssp}"] = "missing component"
                    continue
                with rasterio.open(files[0]) as ds0:
                    prof = ds0.profile.copy()
                    prof.update(count=len(BIOS), compress="deflate", predictor=3, tiled=True,
                                blockxsize=256, blockysize=256, dtype="float32", nodata=float(NODATA))
                tmp = first.with_suffix(".part")
                with rasterio.open(tmp, "w", **prof) as dst:
                    for k, v in enumerate(BIOS, start=1):
                        acc = None
                        cnt = 0
                        for world in worlds:
                            with rasterio.open(win / world / f"{v}.tif") as src:
                                a = src.read(1)
                            valid = np.isfinite(a) & (a > -1000)
                            a = np.where(valid, a, 0.0)
                            acc = a if acc is None else acc + a
                            cnt = cnt + valid.astype(np.int16)
                        mean = np.where(cnt == len(worlds), acc / len(worlds), NODATA).astype(np.float32)
                        dst.write(mean, k)
                        dst.set_band_description(k, v)
                    dst.update_tags(variables=",".join(BIOS), period=period, ssp=ssp,
                                    ensemble="equal-weight mean of 5 GCMs")
                tmp.replace(first)
                summary[f"{tag}_{ssp}"] = "ok"
        (root / "01_climate" / "stack_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
