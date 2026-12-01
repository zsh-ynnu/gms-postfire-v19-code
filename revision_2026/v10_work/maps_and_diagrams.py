"""Render v10 methods diagrams and geographic figures from the locked v9 grid."""
from pathlib import Path
import shutil
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import box

from public_figure_audit import require_matplotlib_panel_alignment

WORK = Path(__file__).resolve().parent
REV = WORK.parent
sys.path.insert(0, str(REV / 'v9_work' / 'regional'))
from plot_burn_history_geography import boundaries, ADM0, GEOMETRY, PREDICTIONS

RUN = REV / 'reanalysis_from_raw' / '23_three_forest_review_followup' / 'run_20261126'
OUT = REV / 'deliverables_v10' / 'figures'
QA = WORK / 'qa'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
TEXT='#20303a'
BLUE='#245c83'
ORANGE='#b64c27'


def save(fig, number):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, json_out=QA/f'fig{number}_alignment.json', strict=True)
    stem=OUT/f'Figure {number}'
    fig.savefig(stem.with_suffix('.png'), dpi=350)
    fig.savefig(stem.with_suffix('.pdf'), dpi=360)
    fig.savefig(stem.with_suffix('.svg'), dpi=360)
    fig.savefig(stem.with_suffix('.tiff'), dpi=600, pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


def card(ax, xy, size, title, detail, color='#dceaf1'):
    x,y=xy; w,h=size
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.007,rounding_size=0.019',
                               facecolor=color,edgecolor='#9babaf',lw=.55))
    ax.text(x+w/2,y+h*.71,title,ha='center',va='center',fontsize=9.1,weight='bold',color=TEXT)
    ax.text(x+w/2,y+h*.35,detail,ha='center',va='center',fontsize=7.6,color=TEXT,linespacing=1.28)


def arrow(ax, start, end):
    ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'-|>','color':'#60727d','lw':.75,'shrinkA':0,'shrinkB':0})


def workflow():
    fig,ax=plt.subplots(figsize=(7.05,3.5)); fig.subplots_adjust(.015,.03,.985,.98)
    ax.set(xlim=(0,1),ylim=(0,1)); ax.set_axis_off()
    for x,title,detail in [(.025,'Annual MODIS NPP','Y−1 and Y+1 to Y+5\nBurned and matched control sites'),
                           (.35,'Historic fire and forest cover','Verified fire years\nPre-fire EBF, DBF and MF'),
                           (.675,'Climate and site inputs','18 CHELSA predictors\nTerrain and soil held fixed')]:
        card(ax,(x,.73),(.30,.235),title,detail)
        arrow(ax,(x+.15,.719),(x+.15,.612))
    card(ax,(.025,.31),(.95,.29),'Two random forest models',
         'Pre-fire NPP from climate, terrain and soil\nAnnual NPP from the same predictors plus time since fire and fire status\nHistorical baseline and six future climates', '#f2f5f6')
    for x,title,detail in [(.025,'Regional forest grid','Fixed fire in both historical burn strata\nGrid RRI and decline area'),
                           (.52,'Matched historical sites','Same events in all seven climate runs\nBurned RRI and change relative to controls')]:
        arrow(ax,(x+.228,.294),(x+.228,.229))
        card(ax,(x,.018),(.455,.20),title,detail,'#f5e8db')
    save(fig,1)


def timeline():
    fig,ax=plt.subplots(figsize=(7.05,2.65)); fig.subplots_adjust(.035,.055,.975,.99)
    ax.set(xlim=(0,1),ylim=(0,1)); ax.set_axis_off()
    ax.text(.02,.925,'Historical event time',fontsize=10.4,weight='bold',color=TEXT)
    labels=['Y−1','Y','Y+1','Y+2','Y+3','Y+4','Y+5']; colors=['#bcd7e8','#f3d3bc']+['#dceaf1']*5
    for i,(label,color) in enumerate(zip(labels,colors)):
        ax.add_patch(FancyBboxPatch((.02+i*.138,.685),.121,.133,boxstyle='round,pad=.005,rounding_size=.014',
                                   facecolor=color,edgecolor='#92a2aa',lw=.53))
        ax.text(.080+i*.138,.752,label,ha='center',va='center',fontsize=10,weight='bold',color=TEXT)
    ax.text(.080,.58,'Reference',ha='center',color=TEXT)
    ax.text(.218,.58,'Fire year',ha='center',color=TEXT)
    ax.text(.633,.58,'Five complete post-fire years',ha='center',color=TEXT)
    ax.text(.02,.432,'Climate windows used with the same event ages',fontsize=10.4,weight='bold',color=TEXT)
    for i,(title,detail) in enumerate([('1981–2010','Historical baseline'),('2041–2070','Mid-century'),('2071–2100','Late century')]):
        card(ax,(.02+i*.322,.048),(.292,.28),title,detail,'#f2f5f6')
    save(fig,4)


def base_map(ax, extent, outlines, simple=False, y=True, x=True):
    ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:]); ax.set_aspect(1/np.cos(np.deg2rad(17)))
    for path,line_width,color in outlines:
        for u,v in path:
            ax.plot(u,v,lw=line_width,color=color,zorder=2)
    if not simple:
        for lat in (12,20):
            ax.axhline(lat,color='#414b52',lw=.46,alpha=.7,ls=(0,(3,4)),zorder=3)
    ax.set_xticks([94,100,106],['94°E','100°E','106°E'])
    ax.set_yticks([6,12,20,28],['6°N','12°N','20°N','28°N'])
    ax.tick_params(labelleft=y,labelbottom=x,length=2,pad=2,labelsize=7)
    for spine in ax.spines.values():
        spine.set_color('#a2afb8'); spine.set_linewidth(.5)


def maps():
    with rasterio.open(PREDICTIONS) as src:
        bounds=src.bounds
        extent=[bounds.left,bounds.right,bounds.bottom,bounds.top]
        valid=src.read_masks(1)>0
        clip=box(extent[0]-.02,extent[2]-.02,extent[1]+.02,extent[3]+.02)
        national=[line for p in sorted(ADM0.glob('gadm41_*_0.json')) for line in boundaries(p,clip)]
        outlines=[(national,.27,'#7d8d99'),(boundaries(GEOMETRY,clip),.37,'#576976')]
        fig,ax=plt.subplots(figsize=(7.03,5.42)); fig.subplots_adjust(.065,.15,.98,.92)
        ax.imshow(np.ma.masked_where(~valid,valid.astype(int)),extent=extent,origin='upper',
                  cmap=ListedColormap(['#e2ebe4']),interpolation='nearest',zorder=1)
        base_map(ax,extent,outlines,simple=True)
        sites=pd.read_csv(RUN/'01_p0_folds'/'fold_assignment_v2.csv')
        assert len(sites)==1380
        tx=src.transform
        palette={2:'#156359',4:'#ac491e',5:'#4f64a9'}
        for ft,g in sites.groupby('forest_type_pre'):
            for cohort,h in g.groupby('cohort'):
                ln=tx.c+(h.cell_col+.5)*tx.a; lt=tx.f+(h.cell_row+.5)*tx.e
                ax.scatter(ln,lt,s=6.0 if cohort=='2003_2007' else 8.8,marker='o' if cohort=='2003_2007' else '^',
                           color=palette[ft],edgecolor='white',linewidth=.20,alpha=.83,zorder=4)
        fig.text(.5,.956,'Common forest grid and historical events',ha='center',fontsize=11,weight='bold',color=TEXT)
        for y,entries in [(.065,[(key,palette[ft],'o') for ft,key in ((2,'EBF'),(4,'DBF'),(5,'MF'))]),
                          (.028,[('2003–2007','#40505a','o'),('2013–2017','#40505a','^'),('Common forest grid','#e2ebe4','s')])]:
            fig.legend([Line2D([],[],color=color,marker=symbol,linestyle='none',markersize=4) for _,color,symbol in entries],
                       [label for label,_,_ in entries],loc='center',bbox_to_anchor=(.51,y),ncol=3,frameon=False)
        save(fig,2)

        fig,axes=plt.subplots(2,3,figsize=(7.06,7.65)); fig.subplots_adjust(.09,.145,.97,.94,hspace=.16,wspace=.10)
        palette=ListedColormap(['#972f25','#c95e3b','#f0aa76','#f2f0e8','#98bece','#5390af','#245c83'])
        bins=[-6,-4,-2,-.25,.25,2,4,6]
        norm=BoundaryNorm(bins,palette.N)
        for i,ax in enumerate(axes.flat):
            data=src.read(8+i,masked=True)
            ax.imshow(data,extent=extent,origin='upper',cmap=palette,norm=norm,interpolation='nearest',zorder=1)
            base_map(ax,extent,outlines,y=i%3==0,x=i>=3)
            ax.set_title(['SSP1-2.6','SSP3-7.0','SSP5-8.5'][i%3] if i<3 else '',fontsize=9.6,weight='bold',pad=5)
        fig.canvas.draw()
        for i,ax in enumerate(axes.flat):
            pos=ax.get_position()
            fig.text(pos.x0,pos.y1+.009,'abcdef'[i],fontsize=9,weight='bold',color=TEXT)
        for i,text in enumerate(['2041–2070','2071–2100']):
            pos=axes[i,0].get_position()
            fig.text(.020,(pos.y0+pos.y1)/2,text,fontsize=9,va='center',ha='center',rotation=90,rotation_mode='anchor',weight='bold')
        cax=fig.add_axes([.232,.063,.542,.024]); cax.set_label('colorbar')
        bar=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=palette),cax=cax,orientation='horizontal',
                         ticks=[-6,-4,-2,0,2,4,6],extend='both')
        bar.ax.tick_params(labelsize=7,length=2,pad=2)
        bar.set_label('Future minus baseline five-year RRI (percentage points)',fontsize=8.5,labelpad=2)
        save(fig,5)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    QA.mkdir(exist_ok=True)
    if '--workflow-only' in sys.argv:
        workflow()
        raise SystemExit(0)
    workflow(); timeline(); maps()
    previous=REV/'deliverables_v9_spatial'
    for extension in ('png','pdf','svg','tiff'):
        shutil.copyfile(previous/f'Figure 7 RRI decline by fire history.{extension}', OUT/f'Figure 7.{extension}')
