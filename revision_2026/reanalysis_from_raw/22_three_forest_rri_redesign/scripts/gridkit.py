"""Fixed grids and the 500 m -> 1 km area-weighted aggregation used everywhere.

Both analysis grids are regular lon/lat grids, so overlaps are exact and can be
computed from the affine parameters alone.  Weights are true spherical areas
(weight ∝ Δλ · (sin φ₂ − sin φ₁)), which is why aggregation is separable into a
longitude pass and a latitude pass.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import rasterio

RUN = Path(__file__).resolve().parents[1]
EARTH_R = 6371007.2  # m, spherical radius used by MODIS

# 1 km grid: CHELSA 30 arc-second lattice clipped to the GMS bounding window.
GRID1K = dict(
    name="chelsa_30arcsec",
    crs="EPSG:4326",
    transform=(0.0083333333, 0.0, 91.99986002315, 0.0, -0.0083333333, 28.999860635150007),
    width=2160,
    height=2880,
)

# 500 m grid: MOD17 native-scale lattice covering the GMS boundary.
GRID500 = dict(
    name="mod17_native500",
    crs="EPSG:4326",
    transform=(0.0044915764, 0.0, 92.1710182657, 0.0, -0.0044915764, 29.2537023909),
    width=3852,
    height=5263,
)

NODATA = {"npp": -32768, "nppqc": 255, "lc": 255, "burn": 65535,
          "static": -9999.0, "country": -32768}


def grid_edges(grid) -> tuple[np.ndarray, np.ndarray]:
    a, _, c, _, e, f = grid["transform"]
    xs = c + a * np.arange(grid["width"] + 1)
    ys = f + e * np.arange(grid["height"] + 1)
    return xs, ys


def cell_centres(grid) -> tuple[np.ndarray, np.ndarray]:
    a, _, c, _, e, f = grid["transform"]
    lon = c + a * (np.arange(grid["width"]) + 0.5)
    lat = f + e * (np.arange(grid["height"]) + 0.5)
    return lon, lat


def cell_area_m2(grid) -> np.ndarray:
    """Pixel area (m²) per row, broadcastable to (height, width)."""
    a, _, _, _, e, f = grid["transform"]
    dlon = math.radians(abs(a))
    lat_top = f + e * np.arange(grid["height"])
    lat_bot = lat_top + e
    area = (EARTH_R ** 2) * dlon * np.abs(np.sin(np.radians(lat_top)) - np.sin(np.radians(lat_bot)))
    return area[:, None].astype(np.float64)


def lonlat_to_cell(grid, lon, lat) -> tuple[np.ndarray, np.ndarray]:
    a, _, c, _, e, f = grid["transform"]
    col = np.floor((np.asarray(lon) - c) / a).astype(np.int64)
    row = np.floor((np.asarray(lat) - f) / e).astype(np.int64)
    inside = (col >= 0) & (col < grid["width"]) & (row >= 0) & (row < grid["height"])
    col = np.clip(col, 0, grid["width"] - 1)
    row = np.clip(row, 0, grid["height"] - 1)
    return row, col, inside


@dataclass
class Overlap:
    """Axis-wise overlap of the 500 m lattice with the 1 km lattice."""

    col_index: np.ndarray   # (2, W500) int32 target 1 km column
    col_weight: np.ndarray  # (2, W500) float64 overlap length in degrees
    row_index: np.ndarray   # (2, H500) int32 target 1 km row
    row_weight: np.ndarray  # (2, H500) float64 |sin(lat) difference| of the overlap

    @classmethod
    def build(cls, g500=GRID500, g1k=GRID1K) -> "Overlap":
        a1, _, c1, _, e1, f1 = g1k["transform"]
        a5, _, c5, _, e5, f5 = g500["transform"]

        def axis_slots(lo, hi, origin, step, n):
            """Target cells whose interval intersects [lo, hi] plus overlap size."""
            k_lo = int(math.floor((lo - origin) / step))
            k_hi = int(math.floor((hi - origin) / step))
            out = []
            for k in sorted({k_lo, k_hi}):
                if 0 <= k < n:
                    t0 = origin + step * k
                    t1 = origin + step * (k + 1)
                    over = min(hi, max(t0, t1)) - max(lo, min(t0, t1))
                    if over > 1e-12:
                        out.append((k, over))
            return out

        col_index = np.zeros((2, g500["width"]), dtype=np.int32)
        col_weight = np.zeros((2, g500["width"]), dtype=np.float64)
        for c in range(g500["width"]):
            lo = min(c5 + a5 * c, c5 + a5 * (c + 1))
            hi = max(c5 + a5 * c, c5 + a5 * (c + 1))
            for slot, (k, over) in enumerate(axis_slots(lo, hi, c1, a1, g1k["width"])):
                col_index[slot, c] = k
                col_weight[slot, c] = over

        row_index = np.full((2, g500["height"]), -1, dtype=np.int32)
        row_weight = np.zeros((2, g500["height"]), dtype=np.float64)
        for r in range(g500["height"]):
            lo = min(f5 + e5 * r, f5 + e5 * (r + 1))
            hi = max(f5 + e5 * r, f5 + e5 * (r + 1))
            for slot, (k, over) in enumerate(axis_slots(lo, hi, f1, e1, g1k["height"])):
                row_index[slot, r] = k
                # weight by the spherical area of the overlapping latitude band
                t0 = f1 + e1 * k
                band_lo = max(lo, min(t0, t0 + e1))
                band_hi = min(hi, max(t0, t0 + e1))
                row_weight[slot, r] = abs(np.sin(np.radians(band_hi)) - np.sin(np.radians(band_lo)))
        return cls(col_index, col_weight, row_index, row_weight)

    def _prepare(self):
        """Flatten the overlap into sparse (source, target, weight) entries."""
        if getattr(self, "_flat", None) is not None:
            return self._flat
        g1k = GRID1K
        src, tgt, wts = [], [], []
        W1 = g1k["width"]
        for ri in range(2):
            rows = self.row_index[ri]
            for ci in range(2):
                cols = self.col_index[ci]
                keep = (rows >= 0)[:, None] & ((self.col_weight[ci] > 0)[None, :])
                rr, cc = np.nonzero(keep)
                w = self.row_weight[ri][rr] * self.col_weight[ci][cc]
                src.append(rr.astype(np.int64) * GRID500["width"] + cc)
                tgt.append(rows[rr].astype(np.int64) * W1 + cols[cc])
                wts.append(w)
        self._flat = (np.concatenate(src), np.concatenate(tgt), np.concatenate(wts))
        return self._flat

    def aggregate(self, values: np.ndarray, valid: np.ndarray | None = None,
                  out_shape=None) -> tuple[np.ndarray, np.ndarray]:
        """Area-weighted mean of a 500 m array onto the 1 km lattice.

        Returns (mean, weight) where weight is the total valid overlap weight.
        """
        g1k = GRID1K
        out_shape = out_shape or (g1k["height"], g1k["width"])
        ncell = out_shape[0] * out_shape[1]
        src, tgt, w = self._prepare()
        vals = np.asarray(values, dtype=np.float64).ravel()[src]
        if valid is None:
            mask = np.isfinite(vals)
        else:
            mask = np.asarray(valid).ravel()[src] & np.isfinite(vals)
        v = np.where(mask, vals, 0.0)
        ww = np.where(mask, w, 0.0)
        num = np.bincount(tgt, weights=v * ww, minlength=ncell)
        den = np.bincount(tgt, weights=ww, minlength=ncell)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(den > 0, num / den, np.nan)
        return mean.reshape(out_shape), den.reshape(out_shape)

    def aggregate_sum(self, values: np.ndarray, out_shape=None):
        g1k = GRID1K
        out_shape = out_shape or (g1k["height"], g1k["width"])
        ncell = out_shape[0] * out_shape[1]
        src, tgt, w = self._prepare()
        vals = np.asarray(values, dtype=np.float64).ravel()[src]
        return np.bincount(tgt, weights=vals * w, minlength=ncell).reshape(out_shape)


def read_band(path: Path, band: int) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read(band)


def stack_meta(path: Path) -> dict:
    with rasterio.open(path) as ds:
        return dict(width=ds.width, height=ds.height, count=ds.count,
                    transform=tuple(ds.transform)[:6], crs=str(ds.crs),
                    descriptions=[ds.descriptions[i] for i in range(ds.count)],
                    dtype=ds.dtypes[0])


def write_grid_specs(path: Path, extra: dict | None = None) -> dict:
    spec = dict(
        grid_1km=dict(GRID1K, cell_area_note="spherical area R²·Δλ·Δsinφ"),
        grid_500m=dict(GRID500, cell_area_note="spherical area R²·Δλ·Δsinφ"),
        hierarchy="500 m cells nest unevenly into 1 km cells; overlaps are exact "
                  "rectangles in lon/lat and are weighted by spherical area",
        created="2026-11-26",
    )
    if extra:
        spec.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec


if __name__ == "__main__":
    ov = Overlap.build()
    print("col slots", ov.col_index.shape, "row slots", ov.row_index.shape)
    # conservation check: sum of overlap weights should equal the full extent
    xs1, _ = grid_edges(GRID1K)
    colsum = ov.col_weight.sum()
    print("col weight sum", round(colsum, 4), "1km width in deg", round(xs1[-1] - xs1[0], 4))
    write_grid_specs(RUN / "03_grids" / "grid_specs.json")
    print("wrote grid_specs.json")
