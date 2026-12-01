"""Refresh the workflow and fire map and assemble the existing maps with revised R charts."""
from pathlib import Path
import runpy
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pymupdf
import rasterio
from shapely.geometry import box

FOLDER = Path(__file__).resolve().parent
from public_figure_audit import require_matplotlib_panel_alignment


def save(fig, title, audit=False):
    stem = FOLDER / title
    fig.canvas.draw()
    if audit:
        require_matplotlib_panel_alignment(fig, json_out=stem.with_suffix(".alignment.json"),
                                          strict=True)
    fig.savefig(stem.with_suffix(".pdf"), dpi=600)
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)


def workflow():
    module = runpy.run_path(str(FOLDER.parents[1] / "v10_work/maps_and_diagrams.py"))
    draw = module["workflow"]
    original_card = module["card"]

    def revised_card(ax, xy, size, title, detail, *style):
        if title == "Regional forest grid":
            detail = "Common grid under fixed fire\nPre- and post-fire NPP, RRI and decline area"
        original_card(ax, xy, size, title, detail, *style)

    draw.__globals__.update(card=revised_card, save=lambda fig, _: save(fig, "Figure 1 workflow v15"))
    draw()


def fire_map():
    source = runpy.run_path(str(FOLDER / "Figure 2 expanded fire events.py"))
    data = pd.read_csv(FOLDER.parent / "source_data/v13_fire_event_geography.csv")
    assert len(data) == 1380 and data["dnbr"].notna().all() and data["dnbr"].max() <= .66
    with rasterio.open(source["GRID"]) as grid:
        bounds, transform = grid.bounds, grid.transform
    clip = box(*bounds)
    lines = [line for path in sorted(source["ADM0"].glob("gadm41_*_0.json"))
             for line in source["boundaries"](path, clip)]
    outline = source["boundaries"](source["STUDY"], clip)
    data["x"] = transform.c + (data.cell_col + .5) * transform.a
    data["y"] = transform.f + (data.cell_row + .5) * transform.e
    matplotlib.rcParams.update({"font.family":"DejaVu Sans", "font.size":8,
                                "pdf.fonttype":42, "svg.fonttype":"none"})
    fig, axes = plt.subplots(1, 2, figsize=(165/25.4, 119/25.4), sharey=True)
    fig.subplots_adjust(left=.08, right=.985, bottom=.155, top=.885, wspace=.12)
    levels = [
        (data.dnbr <= .10, "#A5AFB7", "o", "dNBR ≤ 0.10"),
        ((data.dnbr > .10) & (data.dnbr < .27), "#0072B2", "o", "0.10 < dNBR < 0.27"),
        ((data.dnbr >= .27) & (data.dnbr <= .66), "#D97711", "^", "0.27 ≤ dNBR ≤ 0.66"),
    ]
    annotations = {
        "2003_2007": [("Shan", "Shan", (94.0, 13.7)), ("Phôngsali", "Phongsali", (104.2, 24.9))],
        "2013_2017": [("Chin", "Chin", (94.0, 13.7)), ("Shan", "Shan", (98.6, 24.8)),
                       ("Phôngsali", "Phongsali", (104.4, 24.0))],
    }
    for i, (cohort, sub) in enumerate(data.groupby("cohort", sort=True)):
        ax = axes[i]
        for xs, ys in lines:
            ax.plot(xs, ys, color="#8B9AA6", lw=.37, zorder=1)
        for xs, ys in outline:
            ax.plot(xs, ys, color="#62717B", lw=.51, zorder=1)
        for include, color, marker, _ in levels:
            dots = sub.loc[include[sub.index]]
            ax.scatter(dots.x, dots.y, s=7 if marker=="^" else 4.8, color=color,
                       marker=marker, alpha=.83, linewidth=0, zorder=3)
        ax.set(xlim=(bounds.left,bounds.right), ylim=(bounds.bottom,bounds.top),
               aspect=1/np.cos(np.deg2rad(17)))
        for latitude in (12,20):
            ax.axhline(latitude, color="#B0BAC0", lw=.4, ls=(0,(3,4)), zorder=2)
        ax.set_xticks([94,100,106], labels=["94°E","100°E","106°E"])
        ax.set_yticks([8,12,16,20,24,28], labels=["8°N","12°N","16°N","20°N","24°N","28°N"])
        ax.tick_params(labelleft=i==0, length=2, pad=2, labelsize=7.1)
        ax.set_title(cohort.replace("_","–")+f"  (n = {len(sub):,})",
                     fontsize=9, weight="bold", pad=6)
        for edge in ax.spines.values():
            edge.set(color="#9EABB2", linewidth=.55)
        ax.text(0, 1.025, "ab"[i], transform=ax.transAxes, weight="bold")
        for province, label, at in annotations[cohort]:
            cluster = sub[(sub.province == province) & (sub.zone == "North")]
            assert not cluster.empty
            coordinates = cluster[["x", "y"]]
            mid = coordinates.median()
            point = coordinates.loc[((coordinates-mid)**2).sum(axis=1).idxmin()]
            ax.annotate(label, xy=tuple(point), xytext=at, fontsize=7.4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.8),
                        arrowprops=dict(arrowstyle="-", color="#535F65", lw=.55),
                        zorder=4)
    handles = [Line2D([], [], marker=s, color=c, linestyle="none", label=l, markersize=5)
               for _,c,s,l in levels]
    fig.legend(handles=handles, ncols=3, loc="lower center", bbox_to_anchor=(.5,.042),
               frameon=False, fontsize=7.8, handlelength=1, columnspacing=1.25)
    save(fig, "Figure 4 formal fire locations v15", audit=True)


def assemble():
    """Place the separately generated PDF pages without resampling or redrawing the panels."""
    stem = FOLDER / "Figure 6 RRI spatial patterns v15"
    with pymupdf.open(FOLDER / "Figure 5.pdf") as maps, \
         pymupdf.open(FOLDER / "v15_spatial_stats.pdf") as statistics, \
         pymupdf.open() as combined:
        m, s = maps[0].rect, statistics[0].rect
        assert abs(m.width-s.width)<1
        clip = pymupdf.Rect(0,10,m.width,m.height-8)
        page = combined.new_page(width=m.width,height=clip.height+s.height+1)
        page.show_pdf_page(pymupdf.Rect(0,0,m.width,clip.height),maps,0,clip=clip)
        page.show_pdf_page(pymupdf.Rect(0,clip.height+1,m.width,page.rect.height),statistics,0)
        for label in ("Regional mean", "Share with decline", "Area with decline", "+0.66"):
            assert label in page.get_text()
        if stem.with_suffix(".pdf").exists():
            stem.with_suffix(".pdf").unlink()
        combined.save(stem.with_suffix(".pdf"), garbage=3, deflate=True)
        page.get_pixmap(dpi=600, alpha=False).save(stem.with_suffix(".png"))


if __name__ == "__main__":
    workflow()
    fire_map()
    assemble()
