from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "revision_work" / "npp_validation"
GEE_CSV = OUT / "GMS_uniform10km_stableforest_MOD17A3HGF061_NPP_2014_2017.csv"
TIFF_DIR = (
    ROOT
    / "revision_work"
    / "copernicus_npp_download"
    / "annual_npp_2014_2017_gms_1km"
)
CLMS_RAW_TO_G_C_M2_YR = 1.0 / 2000.0
TIFF_TYPE_SIZE = {2: 1, 3: 2, 4: 4, 5: 8, 12: 8}
TIFF_TYPE_FORMAT = {3: "H", 4: "I", 5: "II", 12: "d"}


def read_tiff_tags(path: Path) -> tuple[dict, str]:
    with path.open("rb") as file:
        endian = ">" if file.read(2) == b"MM" else "<"
        if struct.unpack(endian + "H", file.read(2))[0] != 42:
            raise ValueError(f"Unsupported TIFF format: {path}")
        file.seek(struct.unpack(endian + "I", file.read(4))[0])
        entry_count = struct.unpack(endian + "H", file.read(2))[0]
        tags = {}
        for _ in range(entry_count):
            entry = file.read(12)
            tag, kind, count = struct.unpack(endian + "HHI", entry[:8])
            value_size = TIFF_TYPE_SIZE[kind] * count
            raw = entry[8:12]
            if value_size > 4:
                offset = struct.unpack(endian + "I", raw)[0]
                position = file.tell()
                file.seek(offset)
                raw = file.read(value_size)
                file.seek(position)
            if kind in {3, 4, 12}:
                value = struct.unpack(
                    endian + TIFF_TYPE_FORMAT[kind] * count, raw[:value_size]
                )
            elif kind == 5:
                integers = struct.unpack(endian + "I" * count * 2, raw[:value_size])
                value = tuple(
                    integers[index] / integers[index + 1]
                    for index in range(0, len(integers), 2)
                )
            else:
                value = raw[:value_size]
            tags[tag] = value
    return tags, endian


def read_tiff_array(path: Path) -> tuple[np.ndarray, dict]:
    tags, endian = read_tiff_tags(path)
    width, height = tags[256][0], tags[257][0]
    samples = tags.get(277, (1,))[0]
    rows_per_strip = tags[278][0]
    compression = tags.get(259, (1,))[0]
    if compression not in {1, 8, 32946}:
        raise ValueError(f"Unsupported TIFF compression {compression}")

    image = np.empty((height, width, samples), dtype=np.dtype(endian + "f4"))
    with path.open("rb") as file:
        row = 0
        for offset, byte_count in zip(tags[273], tags[279]):
            file.seek(offset)
            raw = file.read(byte_count)
            if compression in {8, 32946}:
                raw = zlib.decompress(raw)
            strip_rows = min(rows_per_strip, height - row)
            strip = np.frombuffer(
                raw,
                dtype=np.dtype(endian + "f4"),
                count=strip_rows * width * samples,
            ).reshape(strip_rows, width, samples)
            image[row : row + strip_rows] = strip
            row += strip_rows
    return image.astype("float32"), tags


def expected_days(year: int) -> int:
    return 366 if year == 2016 else 365


def sample_copernicus(
    array: np.ndarray,
    tags: dict,
    longitude: float,
    latitude: float,
    full_year_days: int,
) -> tuple[float, float, float, int]:
    width, height = int(tags[256][0]), int(tags[257][0])
    pixel_x, pixel_y = tags[33550][0], tags[33550][1]
    origin_x, origin_y = tags[33922][3], tags[33922][4]
    col = int(math.floor((longitude - origin_x) / pixel_x))
    row = int(math.floor((origin_y - latitude) / pixel_y))
    if not (0 <= row < height and 0 <= col < width):
        return float("nan"), 0.0, float("nan"), 0

    center = float(array[row, col, 0])
    center_days = float(array[row, col, 1])

    r0, r1 = max(0, row - 1), min(height, row + 2)
    c0, c1 = max(0, col - 1), min(width, col + 2)
    npp_window = array[r0:r1, c0:c1, 0]
    day_window = array[r0:r1, c0:c1, 1]
    valid = (
        np.isfinite(npp_window)
        & (npp_window > 0)
        & (day_window >= full_year_days)
    )
    mean3 = float(npp_window[valid].mean()) if valid.any() else float("nan")
    return (
        center * CLMS_RAW_TO_G_C_M2_YR,
        center_days,
        mean3 * CLMS_RAW_TO_G_C_M2_YR,
        int(valid.sum()),
    )


def metrics(frame: pd.DataFrame, clms_column: str) -> dict:
    clean = frame[["mod17_npp_g_c_m2_yr", clms_column]].dropna()
    clean = clean[
        (clean["mod17_npp_g_c_m2_yr"] > 0)
        & (clean[clms_column] > 0)
        & np.isfinite(clean["mod17_npp_g_c_m2_yr"])
        & np.isfinite(clean[clms_column])
    ]
    mod17 = clean["mod17_npp_g_c_m2_yr"].to_numpy(float)
    clms = clean[clms_column].to_numpy(float)
    difference = clms - mod17
    if len(clean) < 2:
        return {"n": int(len(clean))}
    r = float(np.corrcoef(mod17, clms)[0, 1])
    slope, intercept = np.polyfit(mod17, clms, 1)
    return {
        "n": int(len(clean)),
        "mod17_mean": float(mod17.mean()),
        "clms_mean": float(clms.mean()),
        "pearson_r": r,
        "r_squared": r * r,
        "slope": float(slope),
        "intercept": float(intercept),
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "mae": float(np.mean(np.abs(difference))),
        "bias_clms_minus_mod17": float(difference.mean()),
        "pbias_percent": float(100.0 * difference.sum() / mod17.sum()),
    }


def main() -> None:
    if not GEE_CSV.exists():
        raise FileNotFoundError(
            "Place the GEE export in this folder before running:\n"
            f"{GEE_CSV}"
        )

    source = pd.read_csv(GEE_CSV)
    if {"longitude", "latitude"}.issubset(source.columns):
        source["longitude"] = pd.to_numeric(source["longitude"], errors="raise")
        source["latitude"] = pd.to_numeric(source["latitude"], errors="raise")
    elif ".geo" in source.columns:
        geometries = source[".geo"].map(json.loads)
        source["longitude"] = geometries.map(lambda geometry: geometry["coordinates"][0])
        source["latitude"] = geometries.map(lambda geometry: geometry["coordinates"][1])
    else:
        raise ValueError(
            "GEE export must include either longitude/latitude columns or the .geo column"
        )

    required = {"longitude", "latitude"}
    for year in range(2014, 2018):
        required.add(f"npp_mod17_{year}_gC_m2_yr")
        required.add(f"npp_qc_{year}_percent")
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"GEE export is missing columns: {sorted(missing)}")

    records = []
    for year in range(2014, 2018):
        tiles = {}
        for tile_name in ("south", "north"):
            path = TIFF_DIR / f"CLMS_NPP_V2_annual_{year}_GMS_{tile_name}_1km.tif"
            tiles[tile_name] = read_tiff_array(path)

        for sample_id, row in source.iterrows():
            latitude = float(row["latitude"])
            longitude = float(row["longitude"])
            tile = "north" if latitude >= 17.5 else "south"
            center, center_days, mean3, full_year_pixels3 = sample_copernicus(
                tiles[tile][0],
                tiles[tile][1],
                longitude,
                latitude,
                expected_days(year),
            )
            records.append(
                {
                    "sample_id": int(sample_id),
                    "year": year,
                    "longitude": longitude,
                    "latitude": latitude,
                    "mod17_npp_g_c_m2_yr": float(
                        row[f"npp_mod17_{year}_gC_m2_yr"]
                    ),
                    "mod17_npp_qc_percent": float(row[f"npp_qc_{year}_percent"]),
                    "clms_npp_center_g_c_m2_yr": center,
                    "clms_valid_days_center": center_days,
                    "clms_npp_3x3_mean_g_c_m2_yr": mean3,
                    "clms_full_year_pixels_3x3": full_year_pixels3,
                }
            )
        del tiles

    matched = pd.DataFrame(records)
    matched["full_year_center"] = matched["clms_valid_days_center"] >= matched[
        "year"
    ].map(expected_days)
    matched["full_year_3x3"] = matched["clms_full_year_pixels_3x3"] > 0

    summaries = []
    for quality_name, quality_filter in [
        ("all_valid_mod17", matched["mod17_npp_g_c_m2_yr"] > 0),
        (
            "mod17_gapfilled_periods_40pct_or_lower",
            (matched["mod17_npp_g_c_m2_yr"] > 0)
            & (matched["mod17_npp_qc_percent"] <= 40),
        ),
        (
            "mod17_gapfilled_periods_50pct_or_lower",
            (matched["mod17_npp_g_c_m2_yr"] > 0)
            & (matched["mod17_npp_qc_percent"] <= 50),
        ),
    ]:
        for extraction, clms_col, full_year_col in [
            (
                "center",
                "clms_npp_center_g_c_m2_yr",
                "full_year_center",
            ),
            (
                "3x3_mean",
                "clms_npp_3x3_mean_g_c_m2_yr",
                "full_year_3x3",
            ),
        ]:
            valid = matched[quality_filter & matched[full_year_col]].copy()
            for year_label, subset in [("pooled", valid)] + [
                (str(year), valid[valid["year"] == year]) for year in range(2014, 2018)
            ]:
                row = {
                    "sample_design": "independent_uniform_10km_stable_forest",
                    "mod17_quality_filter": quality_name,
                    "clms_extraction": extraction,
                    "year": year_label,
                }
                row.update(metrics(subset, clms_col))
                summaries.append(row)

    summary = pd.DataFrame(summaries)
    matched.to_csv(OUT / "uniform_grid_mod17_copernicus_matched.csv", index=False)
    summary.to_csv(OUT / "uniform_grid_npp_validation_summary.csv", index=False)

    pooled = summary[summary["year"] == "pooled"].sort_values(
        ["r_squared", "rmse"], ascending=[False, True]
    )
    best = pooled.iloc[0]
    report = f"""# Independent uniform-grid NPP cross-product assessment

The assessment used an independent 10 km systematic grid within the GMS stable-
forest domain and did not use the 1317(1) fire-point dataset.

## Best pooled result

- MOD17 quality filter: {best["mod17_quality_filter"]}
- Copernicus extraction: {best["clms_extraction"]}
- n = {int(best["n"]):,}
- r = {best["pearson_r"]:.3f}
- R2 = {best["r_squared"]:.3f}
- RMSE = {best["rmse"]:.1f} g C m-2 yr-1
- MAE = {best["mae"]:.1f} g C m-2 yr-1
- PBIAS = {best["pbias_percent"]:.1f}%

## Ranked pooled results

```
{pooled[["mod17_quality_filter", "clms_extraction", "n", "pearson_r", "r_squared", "rmse", "mae", "pbias_percent"]].round(3).to_string(index=False)}
```
"""
    (OUT / "uniform_grid_NPP_validation_report.md").write_text(
        report, encoding="utf-8"
    )
    metadata = {
        "sample_design": "10 km systematic grid in the native MODIS Sinusoidal projection",
        "study_region": "GMS MKarea boundary",
        "domain": "stable forest in MCD12Q1 LC_Type1 classes 1-5 for all 2014-2017",
        "mod17_product": "MODIS/061/MOD17A3HGF",
        "mod17_qc_interpretation": "Npp_QC is the percentage of annual periods with missing or poor-quality inputs that required interpolation; lower values indicate less gap filling",
        "copernicus_product": "CLMS NPP 300 m V2 RT6 consolidated",
        "interpretation": "Independent cross-product consistency assessment",
    }
    (OUT / "uniform_grid_NPP_validation_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report)


if __name__ == "__main__":
    main()
