"""Summarize where v9 scenario declines occur within two fire-history groups."""

import csv
import json
from zipfile import ZipFile

import numpy as np
import rasterio
from rasterio.features import rasterize

from burn_history_rri import PREDICTIONS, REGIONAL, RUN22, historical_groups


RAW = RUN22.parent
ADM0 = RAW / "03_raw_downloads" / "boundaries"
ADM1 = RAW / "16_counterfactual_spatial_heterogeneity" / "01_inputs" / "gadm"


def administration(grid, forest):
    countries = ["UNASSIGNED"]
    country_shapes = []
    for path in sorted(ADM0.glob("gadm41_*_0.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        country = info["features"][0]["properties"]["GID_0"]
        countries.append(country)
        country_shapes.extend((entry["geometry"], len(countries) - 1) for entry in info["features"])
    options = dict(out_shape=grid.shape, transform=grid.transform, dtype="uint16")
    country_id = rasterize(country_shapes, **options)[forest]

    provinces = [("UNASSIGNED", "Unassigned")]
    province_shapes = []
    for path in sorted(ADM1.glob("gadm41_*_1.json.zip")):
        with ZipFile(path) as archive:
            info = json.loads(archive.read(archive.namelist()[0]))
        for entry in info["features"]:
            properties = entry["properties"]
            provinces.append((properties["GID_0"], properties["NAME_1"]))
            province_shapes.append((entry["geometry"], len(provinces) - 1))
    province_id = rasterize(province_shapes, **options)[forest]
    return country_id, [(code, code) for code in countries], province_id, provinces


def totals(codes, weights, size):
    return np.bincount(codes, weights=weights, minlength=size)


def zone_results(codes, names, group_area, flags, weights):
    domain = group_area.sum()
    for condition, decline, large in flags:
        loss = totals(codes[decline], weights[decline], len(names))
        deep_loss = totals(codes[large], weights[large], len(names))
        all_loss = loss.sum()
        assert np.isclose(all_loss, weights[decline].sum(), rtol=0, atol=1e-6)
        for index, (country, zone) in enumerate(names):
            area = group_area[index]
            if not area:
                continue
            yield dict(comparison=condition, country=country, zone=zone, area_km2=area,
                       share_of_group_area_pct=100 * area / domain,
                       decline_km2=loss[index], decline_pct_of_zone=100 * loss[index] / area,
                       share_of_group_decline_pct=100 * loss[index] / all_loss,
                       decline_at_least_2pp_km2=deep_loss[index],
                       decline_at_least_2pp_pct_of_zone=100 * deep_loss[index] / area)


def main():
    rows = []
    with rasterio.open(PREDICTIONS) as grid:
        forest = grid.read_masks(1) > 0
        assert forest.sum() == 1_044_231
        groups = historical_groups(grid, forest)["any_detection_2001_2022"]
        latitude = grid.transform.f + (np.nonzero(forest)[0] + 0.5) * grid.transform.e
        half = abs(grid.transform.e) / 2
        area = (6371.007181 ** 2 * np.deg2rad(grid.transform.a)
                * (np.sin(np.deg2rad(latitude + half)) - np.sin(np.deg2rad(latitude - half))))
        country, countries, province, provinces = administration(grid, forest)
        labels = [("", region) for region in ("South", "Central", "North")]
        north_central_south = np.digitize(latitude, [12, 20])
        geographies = [
            ("group_total", np.zeros(len(area), dtype=np.int8), [("", "All")]),
            ("latitude_region", north_central_south, labels),
            ("country", country, countries),
            ("adm1", province, provinces),
        ]

        loss = []
        strong = []
        scenarios = []
        for band in range(8, 14):
            assert np.array_equal(grid.read_masks(band) > 0, forest)
            change = grid.read(band)[forest]
            loss.append(change < 0)
            strong.append(change <= -2)
            scenarios.append(grid.descriptions[band - 1].removesuffix("_delta_RRI5_pp"))
        loss = np.array(loss)
        strong = np.array(strong)

        for fire_history, member in groups.items():
            weights = area[member]
            neg_count = loss[:, member].sum(axis=0)
            deep_count = strong[:, member].sum(axis=0)
            flags = list(zip(scenarios, loss[:, member], strong[:, member]))
            flags.extend([
                ("decline_in_at_least_5_scenarios", neg_count >= 5, deep_count >= 5),
                ("decline_in_all_6_scenarios", neg_count == 6, deep_count == 6),
            ])
            for geography, codes, names in geographies:
                local_codes = codes[member]
                group_area = totals(local_codes, weights, len(names))
                assert np.isclose(group_area.sum(), weights.sum(), rtol=0, atol=1e-6)
                rows.extend(dict(fire_history=fire_history, geography=geography, **row)
                            for row in zone_results(local_codes, names, group_area, flags, weights))

    with (REGIONAL / "burn_history_decline_geography.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
