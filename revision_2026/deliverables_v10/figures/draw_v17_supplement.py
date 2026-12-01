"""Draw the full six-scenario atlas at one common scale per mapped variable."""
from pathlib import Path
import runpy
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import rasterio
from shapely.geometry import box

FOLDER = Path(__file__).resolve().parent
from public_figure_audit import require_matplotlib_panel_alignment

geography = runpy.run_path(str(FOLDER/"Figure 2 expanded fire events.py"))
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                     "axes.unicode_minus":True})
NPP = r"$\mathrm{kg\ C\ m^{-2}\ yr^{-1}}$"
CASES = ("SSP1-2.6","SSP3-7.0","SSP5-8.5")


def render(ds, number, title, short, bands, palette, norm, ticks, unit, extend="neither"):
    baseline = len(bands)==1
    bounds = ds.bounds
    limit = box(*bounds)
    borders = [line for path in sorted(geography["ADM0"].glob("gadm41_*_0.json"))
               for line in geography["boundaries"](path,limit)]
    outline = geography["boundaries"](geography["STUDY"],limit)
    fig, axs = plt.subplots(1 if baseline else 2,1 if baseline else 3,squeeze=False,
                            figsize=((116 if baseline else 179)/25.4,(115 if baseline else 184)/25.4))
    fig.subplots_adjust(.095 if not baseline else .105,.14,.975,.89,hspace=.18,wspace=.105)
    fig.text(.53,.98,title,va="top",ha="center",size=10.4,weight="bold",color="#263842")
    for i,(ax,band) in enumerate(zip(axs.flat,bands)):
        row,col=divmod(i,3)
        cells = ds.read(band,masked=True)
        m = ax.imshow(cells,extent=(bounds.left,bounds.right,bounds.bottom,bounds.top),
                      origin="upper",cmap=palette,norm=norm,interpolation="nearest")
        for trace in borders:
            ax.plot(*trace,lw=.34,color="#8A9BA5",zorder=2)
        for trace in outline:
            ax.plot(*trace,lw=.44,color="#697981",zorder=2)
        for lat in (12,20):
            ax.axhline(lat,lw=.42,ls=(0,(3,4)),color="#6D7D87",zorder=3)
        ax.set(xlim=(bounds.left,bounds.right),ylim=(bounds.bottom,bounds.top),
               aspect=1/np.cos(np.deg2rad(17)))
        ax.set_xticks([94,100,106],labels=["94°E","100°E","106°E"])
        ax.set_yticks([8,12,16,20,24,28],labels=["8°N","12°N","16°N","20°N","24°N","28°N"])
        ax.tick_params(labelleft=col==0,labelbottom=baseline or row==1,size=2,pad=2,labelsize=7.1)
        for spine in ax.spines.values():
            spine.set(color="#9AA9AF",linewidth=.48)
        if not baseline:
            if row==0:
                ax.set_title(CASES[col],size=9.1,weight="bold",pad=6)
            ax.text(0,1.023,"abcdef"[i],transform=ax.transAxes,weight="bold",size=8.8)
        v = cells.compressed()
        print(f"A{number} band {band}: [{v.min():.5f}, {v.max():.5f}], "
              f"outside display: {100*np.mean((v<norm.vmin)|(v>norm.vmax)):.3f}%",flush=True)
    fig.canvas.draw()
    if not baseline:
        for i,period in enumerate(("2041–2070","2071–2100")):
            r=axs[i,0].get_position()
            fig.text(.024,(r.y0+r.y1)/2,period,ha="center",va="center",rotation=90,
                     size=9.5,weight="bold",color="#263842")
    cb = fig.colorbar(m,cax=fig.add_axes((.30,.079 if baseline else .059,.45,.016)),orientation="horizontal",
                      ticks=ticks,extend=extend)
    cb.ax.tick_params(labelsize=8,length=2,pad=2)
    cb.outline.set_linewidth(.42)
    cb.set_label(unit,size=8.4,labelpad=3)
    fig.canvas.draw()
    stem = FOLDER/f"Figure A{number} {short} v17"
    if not baseline:
        require_matplotlib_panel_alignment(fig,axes=list(axs.flat),
                                          json_out=stem.with_suffix(".alignment.json"),strict=True)
    fig.savefig(stem.with_suffix(".pdf"),dpi=525)
    fig.savefig(stem.with_suffix(".png"),dpi=525)
    plt.close(fig)


def main():
    with rasterio.open(FOLDER.parent/"source_data/v17_scenario_map_source.tif") as ds:
        assert ds.count==19
        temperature=mpl.colors.LinearSegmentedColormap.from_list("temperature",
                    ["#FAF7DB","#F8C77D","#E08143","#B94931","#7C2525"])
        rain=mpl.colors.LinearSegmentedColormap.from_list("rain",
             ["#9C492A","#D48751","#F5E6D1","#F4F4ED","#BADEE1","#5498AD","#226189"])
        baseline=mpl.colors.LinearSegmentedColormap.from_list("npp",
                 ["#EEF1D8","#B0D1A5","#72AC94","#3B8382","#174D56"])
        change=mpl.colors.LinearSegmentedColormap.from_list("nppchange",
               ["#863123","#D6895E","#F6F2E7","#83B6C5","#285D7C"])
        render(ds,3,"Annual mean temperature change","temperature maps",range(2,8),
               temperature,Normalize(0,6),[0,1,2,3,4,5,6],"Change (°C)")
        render(ds,4,"Annual precipitation change","precipitation maps",range(8,14),
               rain,TwoSlopeNorm(vmin=-15,vcenter=0,vmax=30),[-15,-10,-5,0,10,20,30],
               "Change (%)","both")
        render(ds,5,"Historical post-fire NPP (1981–2010 climate)","baseline NPP map",[1],
               baseline,Normalize(.75,1.85),[.8,1,1.2,1.4,1.6,1.8],NPP)
        render(ds,6,"Change in mean NPP in post-fire years 1–5","NPP change maps",range(14,20),
               change,TwoSlopeNorm(vmin=-.30,vcenter=0,vmax=.30),
               [-.30,-.15,0,.15,.30],f"Change ({NPP})","both")


if __name__=="__main__":
    main()
