"""Map v9 RRI declines in the two strata of historical fire detection."""

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import rasterio
from shapely.geometry import box, shape
from shapely.ops import unary_union

from public_figure_audit import require_matplotlib_panel_alignment
from burn_history_rri import PREDICTIONS, REGIONAL, historical_groups
from burn_history_decline_geography import ADM0, RAW


OUT = REGIONAL.parents[1] / "deliverables_v9_spatial"
QA = REGIONAL.parent / "spatial_qa"
GEOMETRY = RAW / "16_counterfactual_spatial_heterogeneity" / "07_maps_python" / "arrays" / "study_boundary.geojson"
FONT = 8
NAMES = [("MMR", 96, 21.4), ("CHN", 102.1, 25.5), ("LAO", 102.4, 19.1),
         ("THA", 100.5, 14.65), ("KHM", 104.7, 12.8), ("VNM", 108.8, 9.7)]
PALETTES = [
    (['#e0e3e5', '#f6c59e', '#df8140', '#a83925'], ['No decline', '<2', '2 to <4', '≥4']),
    (['#e0e3e5', '#f5ccaa', '#e38e49', '#a83925'], ['0', '1–2', '3–5', '6']),
]


def boundaries(path, clip):
    document = json.loads(path.read_text(encoding="utf-8"))
    outlines = unary_union([shape(f["geometry"]).simplify(0.022, preserve_topology=True)
                            for f in document["features"]]).boundary.intersection(clip)
    return [line.xy for line in getattr(outlines, "geoms", [outlines])
            if line.geom_type == "LineString" and not line.is_empty]


def read_layers():
    with rasterio.open(PREDICTIONS) as src:
        forest = src.read_masks(1) != 0
        assert src.descriptions[12] == "2100_ssp585_delta_RRI5_pp"
        groups = historical_groups(src, forest)["any_detection_2001_2022"]
        values = src.read(list(range(8, 14)))[:, forest]
        bounds = src.bounds
        extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    ssp = values[-1]
    strength = (ssp < 0).astype(np.int8) + (ssp <= -2) + (ssp <= -4)
    counts = (values < 0).sum(axis=0)
    recurrence = (counts >= 1).astype(np.int8) + (counts >= 3) + (counts == 6)
    layers = []
    for mask in groups.values():
        target = np.zeros(forest.shape, dtype=bool)
        target[forest] = mask
        for source in (strength, recurrence):
            layer = np.full(forest.shape, -1, dtype=np.int8)
            layer[target] = source[mask]
            layers.append(np.ma.masked_invalid(np.ma.masked_less(layer, 0)))
    return extent, layers


def main():
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": FONT, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": .45, "xtick.major.width": .45, "ytick.major.width": .45})
    extent, layers = read_layers()
    clip = box(extent[0] - .05, extent[2] - .05, extent[1] + .05, extent[3] + .05)
    countries = [line for path in sorted(ADM0.glob("gadm41_*_0.json")) for line in boundaries(path, clip)]
    study = boundaries(GEOMETRY, clip)
    fig, axes = plt.subplots(2, 2, figsize=(7.07, 8.65), sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, right=.96, top=.897, bottom=.104, wspace=.17, hspace=.17)
    for i, (ax, layer) in enumerate(zip(axes.flat, layers)):
        colors, _ = PALETTES[i % 2]
        cmap = ListedColormap(colors)
        ax.imshow(layer, extent=extent, origin="upper", interpolation="nearest", cmap=cmap,
                  norm=BoundaryNorm(np.arange(-.5, 4.5), cmap.N), zorder=1)
        for x, y in countries:
            ax.plot(x, y, color="#858e92", lw=.35, zorder=2)
        for x, y in study:
            ax.plot(x, y, color="#495055", lw=.44, zorder=3)
        for lat in (12, 20):
            ax.axhline(lat, color="#414b52", lw=.50, linestyle=(0, (3, 4)), alpha=.75, zorder=3)
        ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
        ax.set_aspect(1 / np.cos(np.deg2rad(17)))
        ax.set_xticks([94, 100, 106], ["94°E", "100°E", "106°E"])
        ax.set_yticks([6, 12, 20, 28], ["6°N", "12°N", "20°N", "28°N"])
        ax.tick_params(length=2, pad=3, labelsize=7.5, colors="#404950")
        for name, x, y in NAMES:
            ax.text(x, y, name, fontsize=7.0, color="#24343a", ha="center", va="center", zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=.7, alpha=.9))
        for spine in ax.spines.values():
            spine.set_edgecolor("#b0b8be")

    fig.canvas.draw()
    for j, heading in enumerate(["Late century SSP5-8.5", "Decline across six future runs"]):
        pos = axes[0, j].get_position()
        fig.text((pos.x0 + pos.x1) / 2, .937, heading, ha="center", fontsize=10,
                 color="#19252c", weight="bold")
    for row, (title, figures) in enumerate([
        ("Historical burn detected", ["43.2% declined", "21.6% declined in all six"]),
        ("No historical burn detected", ["49.3% declined", "24.7% declined in all six"]),
    ]):
        pos = axes[row, 0].get_position()
        fig.text(.017, (pos.y0 + pos.y1) / 2, title, rotation="vertical", rotation_mode="anchor", ha="center", va="center",
                 fontsize=8.9, color="#19252c", weight="bold")
        for index, label in enumerate(figures):
            pos = axes[row, index].get_position()
            fig.text(pos.x0, pos.y1 + .012, "abcd"[2 * row + index], ha="left",
                     fontsize=10, weight="bold", color="#182329")
            fig.text((pos.x0 + pos.x1) / 2, pos.y1 + .012, label, ha="center", color="#364750", fontsize=8.4)

    for j, (title, (colors, labels)) in enumerate(zip(
            ["RRI decline (percentage points)", "Number of runs with lower RRI"], PALETTES)):
        pos = axes[1, j].get_position()
        fig.legend([Patch(facecolor=color, edgecolor="none") for color in colors], labels,
                   title=title, title_fontsize=8, loc="upper center",
                   bbox_to_anchor=((pos.x0 + pos.x1) / 2, .073), ncol=4, frameon=False,
                   handlelength=1, handletextpad=.36, columnspacing=.78, fontsize=7.3)
    fig.legend([Line2D([], [], color="#495055", lw=.55),
                Line2D([], [], color="#414b52", lw=.55, linestyle=(0, (3, 4)))],
               ["Study boundary", "Latitude-zone boundary"], loc="lower center",
               bbox_to_anchor=(.55, .004), fontsize=7.3, ncol=2, frameon=False)

    OUT.mkdir(exist_ok=True)
    QA.mkdir(exist_ok=True)
    require_matplotlib_panel_alignment(fig, json_out=str(QA / "fig7_alignment.json"),
                                       tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    stem = OUT / "Figure 7 RRI decline by fire history"
    fig.savefig(stem.with_suffix(".pdf"), dpi=450)
    fig.savefig(stem.with_suffix(".svg"), dpi=450)
    fig.savefig(stem.with_suffix(".png"), dpi=350)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    main()
