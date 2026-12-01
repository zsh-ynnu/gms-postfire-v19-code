"""Draw the 75% expansion cohort and preserve the v11 prediction footprint."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box, shape
from shapely.ops import unary_union

OUT = Path(__file__).resolve().parent
REV = OUT.parents[1]
RAW = REV / "reanalysis_from_raw"
INPUTS = RAW / "24_expanded_fire_events" / "outputs"
ADM0 = RAW / "03_raw_downloads" / "boundaries"
STUDY = RAW / "16_counterfactual_spatial_heterogeneity/07_maps_python/arrays/study_boundary.geojson"
GRID = REV / "v9_work/regional/legacy_forest_rri_and_deltas.tif"
STEM = OUT / "Figure 2 expanded fire events"
COLORS = {2: "#116A61", 4: "#B14621", 5: "#534A96"}
TYPES = {2: "EBF", 4: "DBF", 5: "MF"}
PERIODS = [(2003, 2007), (2008, 2012), (2013, 2017)]
FOREST = "#E2E9E3"
INK = "#20303A"


def boundaries(path, clip):
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    simplified = [shape(feature["geometry"]).simplify(0.022, preserve_topology=True)
                  for feature in features]
    outlines = unary_union(simplified).boundary.intersection(clip)
    return [line.xy for line in getattr(outlines, "geoms", [outlines])
            if line.geom_type == "LineString" and not line.is_empty]


def read_data():
    events = pd.read_parquet(INPUTS / "sampled_events.parquet")
    assert len(events) == 17234 and events.event_id.is_unique
    assert events[["lon", "lat"]].notna().all().all()
    assert events.fire_year.between(2003, 2017).all()
    assert events.burn_pct.ge(75).all()
    assert events["baseline_inputs_complete"].sum() == 14241
    assert events["matched"].sum() == 13589
    assert events.forest_type_pre.value_counts().to_dict() == {2: 11740, 4: 2607, 5: 2887}
    with rasterio.open(GRID) as src:
        bounds = src.bounds
        valid = src.read_masks(1) > 0
        assert valid.sum() == 1044231
        transform = src.transform
    assert np.allclose(events.lon, transform.c + (events.cell_col + 0.5) * transform.a)
    assert np.allclose(events.lat, transform.f + (events.cell_row + 0.5) * transform.e)
    assert events.lon.between(bounds.left, bounds.right).all()
    assert events.lat.between(bounds.bottom, bounds.top).all()
    clip = box(*bounds)
    countries = [uv for path in sorted(ADM0.glob("gadm41_*_0.json")) for uv in boundaries(path, clip)]
    assert countries
    return events, valid, bounds, countries, boundaries(STUDY, clip)


def draw():
    from public_figure_audit import require_matplotlib_panel_alignment

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 7.1, "pdf.fonttype": 42,
        "svg.fonttype": "none", "axes.linewidth": .5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    })
    events, valid, bounds, countries, study = read_data()
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    forest = np.ma.masked_where(~valid, valid.astype(np.uint8))
    fig, axes = plt.subplots(1, 3, figsize=(183/25.4, 104/25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.066, right=.982, bottom=.137, top=.875, wspace=.104)
    plotted = []
    for i, (ax, (first, last)) in enumerate(zip(axes, PERIODS)):
        group = events.loc[events.fire_year.between(first, last)]
        plotted.append(len(group))
        ax.imshow(forest, extent=extent, origin="upper", cmap=ListedColormap([FOREST]),
                  interpolation="nearest", zorder=1)
        for xs, ys in countries:
            ax.plot(xs, ys, color="#A5AFB3", lw=.34, zorder=2)
        for xs, ys in study:
            ax.plot(xs, ys, color="#62717B", lw=.48, zorder=2)
        for forest_type in (2, 5, 4):
            subset = group[group.forest_type_pre == forest_type]
            ax.scatter(subset.lon, subset.lat, s=2.25, color=COLORS[forest_type], alpha=.76,
                       linewidth=0, rasterized=True, zorder=3)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_aspect(1 / np.cos(np.deg2rad(17)))
        ax.set_xticks([94, 100, 106], ["94°E", "100°E", "106°E"])
        ax.set_yticks([8, 16, 24], ["8°N", "16°N", "24°N"])
        ax.tick_params(labelleft=i == 0, length=2.1, pad=2.1, labelsize=6.9)
        for spine in ax.spines.values():
            spine.set_color("#97A2A9")
        ax.set_title(f"{first}–{last}   (n = {len(group):,})", fontsize=8.1, pad=5, weight="bold")
    assert sum(plotted) == len(events)
    fig.canvas.draw()
    for key, ax in zip("abc", axes):
        pos = ax.get_position()
        fig.text(pos.x0, pos.y1 + .014, key, fontsize=8.2, weight="bold")
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=COLORS[v], markersize=4.1, label=TYPES[v])
        for v in (2, 4, 5)
    ] + [Patch(facecolor=FOREST, edgecolor="#BBC8BD", linewidth=.45, label="Common forest grid")]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.52,.027),
               handlelength=1.15, columnspacing=1.55, frameon=False, fontsize=7.3)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=STEM.with_suffix(".alignment.json"), strict=True)
    for suffix in (".png", ".tiff", ".svg", ".pdf"):
        kwargs = {"dpi": 600}
        if suffix == ".tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(STEM.with_suffix(suffix), **kwargs)
    print("Event counts by period:", plotted)
    print("Unique grid cells:", events[["cell_row", "cell_col"]].drop_duplicates().shape[0])
    source = events[["event_id", "fire_id", "fire_year", "cell_row", "cell_col", "lon", "lat",
                     "forest_type_pre", "burn_pct", "baseline_inputs_complete", "matched"]].copy()
    source["forest_type"] = source.forest_type_pre.map(TYPES)
    source.to_csv(OUT.parent / "source_data/Figure 2 expanded fire events.csv", index=False,
                  encoding="utf-8-sig")
    plt.close(fig)


if __name__ == "__main__":
    draw()
