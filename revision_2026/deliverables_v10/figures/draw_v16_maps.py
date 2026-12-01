"""Draw paired map panels and assemble the map and R statistics PDFs."""
from pathlib import Path
import runpy
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize, TwoSlopeNorm
import numpy as np
import pymupdf
import rasterio
from shapely.geometry import box

FOLDER = Path(__file__).resolve().parent
from public_figure_audit import require_matplotlib_panel_alignment

mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,
                     "pdf.fonttype":42,"svg.fonttype":"none"})
WIDTH = 179.324
SOURCE = FOLDER.parent/"source_data/v16_climate_npp_map_source.tif"
geography = runpy.run_path(str(FOLDER/"Figure 2 expanded fire events.py"))


def draw_maps(fig_number):
    with rasterio.open(SOURCE) as ds:
        bounds = ds.bounds
        clip = box(*bounds)
        if fig_number == 3:
            first = ListedColormap(["#FFEBBE","#FDD18B","#F7A858","#E2783A","#BB4932","#882B25"])
            second = ListedColormap(["#C98A57","#E7F0F2","#B6D2DE","#78AABE","#4F89AA","#346A93","#204B70"])
            plots = [
                (1,"Temperature change",first,BoundaryNorm(np.arange(3,6.01,.5),6)),
                (2,"Precipitation change",second,BoundaryNorm([-3,0,4,8,12,16,20,29],7)),
            ]
            fig, axes = plt.subplots(1,2,figsize=(WIDTH/25.4,107/25.4))
            fig.subplots_adjust(.085,.235,.97,.865,wspace=.12)
            fig.text(.5,.976,"SSP5-8.5   |   2071–2100 versus 1981–2010",ha="center",
                     va="top",fontsize=9.4,weight="bold",color="#20303A")
        else:
            npp = ListedColormap(["#EEF1D8","#D7E5B7","#B0D1A5","#7CB99A","#4C9788","#2B7476","#174D56"])
            delta = ListedColormap(["#863123","#BB5D37","#E59F6D","#F0D3AE","#F6F2E7",
                                    "#C9E0E2","#8CBAC5","#5189A3","#285D7C"])
            cscale = TwoSlopeNorm(vmin=-.30,vcenter=0,vmax=.30)
            plots = [(3,"Historical baseline",npp,Normalize(vmin=.75,vmax=1.85)),
                     (4,"2041–2070 change",delta,cscale),(5,"2071–2100 change",delta,cscale)]
            fig, axes = plt.subplots(1,3,figsize=(WIDTH/25.4,98/25.4))
            fig.subplots_adjust(.072,.225,.98,.855,wspace=.115)
            fig.text(.5,.974,"Post-fire mean NPP (years 1–5)  |  Future maps: SSP5-8.5",ha="center",va="top",
                     fontsize=9.6,weight="bold",color="#20303A")
        borders = [line for path in sorted(geography["ADM0"].glob("gadm41_*_0.json"))
                   for line in geography["boundaries"](path,clip)]
        outline = geography["boundaries"](geography["STUDY"],clip)
        for i,(ax,(band,title,palette,norm)) in enumerate(zip(axes,plots)):
            layer = ds.read(band,masked=True)
            image = ax.imshow(layer,extent=(bounds.left,bounds.right,bounds.bottom,bounds.top),
                              origin="upper",cmap=palette,norm=norm,interpolation="nearest")
            for line in borders:
                ax.plot(*line,color="#8C9AA0",linewidth=.32,zorder=2)
            for line in outline:
                ax.plot(*line,color="#687A82",linewidth=.40,zorder=2)
            for lat in (12,20):
                ax.axhline(lat,color="#6A7B84",lw=.48,ls=(0,(3,4)),zorder=3)
            ax.set(xlim=(bounds.left,bounds.right),ylim=(bounds.bottom,bounds.top),
                   aspect=1/np.cos(np.deg2rad(17)))
            ax.set_xticks([94,100,106],labels=["94°E","100°E","106°E"])
            ax.set_yticks([8,12,16,20,24,28],labels=["8°N","12°N","16°N","20°N","24°N","28°N"])
            ax.tick_params(labelleft=i==0,length=2,pad=2,labelsize=7)
            ax.set_title(title,fontsize=8.9,weight="bold",pad=6)
            ax.text(0,1.023,"abc"[i],transform=ax.transAxes,weight="bold",fontsize=9)
            for spine in ax.spines.values():
                spine.set(color="#9AA8AE",linewidth=.46)
            if i == 0:
                first_image = image
            elif i == 1:
                second_image = image
    fig.canvas.draw()
    first_rect, second_rect = [a.get_position() for a in axes[:2]]
    if fig_number == 3:
        configs = [(first_image,first_rect.x0,first_rect.width,[3,4,5,6],"°C","neither"),
                   (second_image,second_rect.x0,second_rect.width,[-3,0,8,16,29],"%","neither")]
    else:
        configs = [(first_image,first_rect.x0+.004,first_rect.width-.012,[.8,1.2,1.6,1.8],
                    r"$\mathrm{kg\ C\ m^{-2}\ yr^{-1}}$","neither"),
                   (second_image,second_rect.x0+.023,axes[-1].get_position().x1-second_rect.x0-.043,
                    [-.30,-.15,0,.15,.30],r"Change ($\mathrm{kg\ C\ m^{-2}\ yr^{-1}}$)","both")]
    for image,left,width,ticks,units,extend in configs:
        cax = fig.add_axes((left,.109,width,.023))
        cbar = fig.colorbar(image,cax=cax,orientation="horizontal",ticks=ticks,
                            extend=extend,spacing="proportional")
        cbar.ax.tick_params(labelsize=7.6,length=1.9,pad=2)
        cbar.outline.set_linewidth(.35)
        cbar.set_label(units,fontsize=8,labelpad=3)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=FOLDER/f"Figure {fig_number} maps v16.alignment.json",
                                      strict=True,axes=axes)
    fig.savefig(FOLDER/f"v16_figure{fig_number}_maps.pdf",dpi=550)
    plt.close(fig)


def combine(top,bottom,title):
    output = FOLDER/title
    with pymupdf.open(top) as a, pymupdf.open(bottom) as b, pymupdf.open() as doc:
        width = b[0].rect.width
        height = width*a[0].rect.height/a[0].rect.width
        page = doc.new_page(width=width,height=height+b[0].rect.height+1)
        page.show_pdf_page(pymupdf.Rect(0,0,width,height),a,0)
        page.show_pdf_page(pymupdf.Rect(0,height+1,width,page.rect.height),b,0)
        if output.with_suffix(".pdf").exists():
            output.with_suffix(".pdf").unlink()
        doc.save(output.with_suffix(".pdf"),garbage=3,deflate=True)
        page.get_pixmap(dpi=550,alpha=False).save(output.with_suffix(".png"))


if __name__ == "__main__":
    draw_maps(3)
    draw_maps(5)
    for n, title in [(3,"Climate patterns"),(4,"Fire samples and severity"),(5,"NPP patterns")]:
        top = FOLDER/f"v16_figure{n}_maps.pdf" if n != 4 else FOLDER/"Figure 4 formal fire locations v15.pdf"
        combine(top,FOLDER/f"v16_figure{n}_statistics.pdf",f"Figure {n} {title} v16")
