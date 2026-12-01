"""Stratify the published v9 regional grid by MCD64A1 fire history."""

from pathlib import Path
import csv

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject


REGIONAL = Path(__file__).resolve().parent
RUN22 = REGIONAL.parents[1] / "reanalysis_from_raw" / "22_three_forest_rri_redesign"
PREDICTIONS = REGIONAL / "legacy_forest_rri_and_deltas.tif"
BURN_DATES = RUN22 / "11_gee" / "burn_500m.tif"
BURN_FRACTIONS = RUN22 / "03_grids" / "grid1k" / "1km_burn_frac.tif"


def historical_groups(grid, forest):
    with rasterio.open(BURN_DATES) as burn, rasterio.open(BURN_FRACTIONS) as fraction:
        assert (fraction.crs, fraction.transform, fraction.shape) == (grid.crs, grid.transform, grid.shape)
        years = range(2001, 2023)
        full = np.zeros(burn.shape, dtype=np.uint8)
        study = np.zeros_like(full)
        complete = np.ones_like(full)
        max_fraction = np.zeros(grid.shape, dtype=np.uint8)
        for band, year in enumerate(years, start=1):
            assert burn.descriptions[band - 1] == f"BurnDate_{year}"
            assert fraction.descriptions[band - 1] == f"BurnFrac_{year}"
            dates = burn.read(band)
            detected = (dates >= 1) & (dates <= 366)
            np.minimum(complete, dates <= 366, out=complete)
            np.maximum(full, detected, out=full)
            if 2003 <= year <= 2017:
                np.maximum(study, detected, out=study)
            np.maximum(max_fraction, fraction.read(band), out=max_fraction)

        warp = dict(src_transform=burn.transform, src_crs=burn.crs,
                    dst_transform=grid.transform, dst_crs=grid.crs)
        coverage = np.zeros(grid.shape, dtype=np.float32)
        reproject(complete, coverage, resampling=Resampling.average, **warp)
        assert np.all(coverage[forest] == 1), "Incomplete exported fire raster coverage"

        footprints = []
        for extent in (full, study):
            target = np.zeros(grid.shape, dtype=np.uint8)
            reproject(extent, target, resampling=Resampling.max, **warp)
            footprints.append(target[forest] > 0)

    ever, during_study = footprints
    majority = max_fraction[forest] >= 50
    assert not np.any(during_study & ~ever) and not np.any(majority & ~ever)
    return {
        "all_v9_forest": {"all": np.ones_like(ever)},
        "any_detection_2001_2022": {"detected": ever, "not_detected": ~ever},
        "any_detection_2003_2017": {"detected": during_study, "not_detected": ~during_study},
        "max_annual_coverage_2001_2022": {
            "at_least_50_percent": majority,
            "detected_below_50_percent": ever & ~majority,
            "not_detected": ~ever,
        },
    }


def main():
    with rasterio.open(PREDICTIONS) as grid:
        forest = grid.read_masks(1) > 0
        assert forest.sum() == 1_044_231 and grid.count == 13
        grouping = historical_groups(grid, forest)
        latitude = grid.transform.f + (np.nonzero(forest)[0] + 0.5) * grid.transform.e
        half_cell = abs(grid.transform.e) / 2
        cell_area = (6371.007181 ** 2 * np.deg2rad(grid.transform.a)
                     * (np.sin(np.deg2rad(latitude + half_cell))
                        - np.sin(np.deg2rad(latitude - half_cell))))
        area_total = cell_area.sum()
        total_cells = len(cell_area)
        baseline = grid.read(1)[forest].astype(np.float64)
        assert np.isclose(baseline.mean(), 97.9201886, rtol=0, atol=1e-6)
        rows = []
        for band in range(1, 8):
            world = grid.descriptions[band - 1].removesuffix("_RRI5_pct")
            assert np.array_equal(grid.read_masks(band) > 0, forest)
            rri = grid.read(band)[forest].astype(np.float64)
            if band > 1:
                assert grid.descriptions[band + 5] == f"{world}_delta_RRI5_pp"
                delta = grid.read(band + 6)[forest].astype(np.float64)
                # The archived delta was computed before rounding the individual RRI values.
                np.testing.assert_allclose(delta, rri - baseline, atol=2e-5, rtol=0)
            else:
                delta = np.zeros_like(rri)
            for definition, groups in grouping.items():
                assert np.all(np.sum(list(groups.values()), axis=0) == 1)
                loss_areas = []
                delta_sums = []
                for name, member in groups.items():
                    a = cell_area[member]
                    d = delta[member]
                    area = a.sum()
                    loss = a[d < 0].sum()
                    loss_areas.append(loss)
                    delta_sums.append(d.sum())
                    rows.append(dict(
                        grouping=definition, fire_history=name, world=world,
                        cells=int(member.sum()), area_km2=area,
                        v9_area_pct=100 * area / area_total,
                        baseline_rri_pct=baseline[member].mean(), rri_pct=rri[member].mean(),
                        delta_pp=d.mean(), contribution_to_v9_delta_pp=d.sum() / total_cells,
                        area_weighted_rri_pct=np.average(rri[member], weights=a),
                        area_weighted_delta_pp=np.average(d, weights=a),
                        decline_area_km2=loss, decline_area_pct=100 * loss / area,
                        loss_at_least_2pp_area_pct=100 * a[d <= -2].sum() / area,
                        increase_area_pct=100 * a[d > 0].sum() / area,
                        unchanged_area_pct=100 * a[d == 0].sum() / area,
                    ))
                assert np.isclose(sum(loss_areas), cell_area[delta < 0].sum(), rtol=0, atol=1e-7)
                assert np.isclose(sum(delta_sums), delta.sum(), rtol=0, atol=1e-7)

    with (REGIONAL / "burn_history_rri.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
