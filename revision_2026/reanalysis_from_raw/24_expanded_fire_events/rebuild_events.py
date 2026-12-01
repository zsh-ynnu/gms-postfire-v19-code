"""Rebuild a continuous event inventory on the CHELSA 30 arc-sec grid."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


RUN = Path(__file__).resolve().parent
RAW = RUN.parent
OLD = RAW / '22_three_forest_rri_redesign'
V10 = RAW / '23_three_forest_review_followup' / 'run_20261126'
GRID = OLD / '03_grids/grid1k'
CLIMATE = OLD / '01_climate/stacks'
REGIONAL = RAW.parent / 'v9_work/regional/legacy_forest_rri_and_deltas.tif'
BOUNDARY = RAW / '16_counterfactual_spatial_heterogeneity/07_maps_python/arrays/study_boundary.geojson'
OUT = RUN / 'outputs'
SUPP = RUN / 'input_extension'
TYPES = {2: 'EBF', 4: 'DBF', 5: 'MF'}


def rd(dataset, name):
    return dataset.read(dataset.descriptions.index(name) + 1)


def layer(dataset, series, year):
    name = f'{series}_{year}'
    if name in dataset.descriptions:
        return rd(dataset, name)
    with rasterio.open(SUPP / f'{series}_{year}.tif') as alt:
        if (alt.crs, alt.transform, alt.shape) != (dataset.crs, dataset.transform, dataset.shape):
            raise ValueError(f'Grid mismatch for {name}')
        return alt.read(1)


def footprint(src):
    gms = json.loads(BOUNDARY.read_text(encoding='utf-8'))
    return rasterize([item['geometry'] for item in gms['features']], out_shape=src.shape,
                     transform=src.transform, dtype='uint8').astype(bool)


def fire_components(date, burn, inside):
    """Connect eight-neighbour burn cells observed no more than 30 days apart."""
    support = (date != 0) & burn & inside
    hh, ww = date.shape
    index = np.full(date.shape, -1, dtype='int32')
    index[support] = np.arange(support.sum(), dtype='int32')
    date = date.astype('int16', copy=False)
    ends_a, ends_b = [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sm = (slice(0, hh - dy), slice(max(0, -dx), min(ww, ww - dx)))
        nb = (slice(dy, hh), slice(max(0, dx), min(ww, ww + dx)))
        a, b = index[sm], index[nb]
        edge = (a >= 0) & (b >= 0) & (np.abs(date[sm]-date[nb]) <= 30)
        ends_a.append(a[edge]); ends_b.append(b[edge])
    ij = np.concatenate(ends_a), np.concatenate(ends_b)
    graph = coo_matrix((np.ones(len(ij[0]), dtype='uint8'), ij), shape=(support.sum(), support.sum())).tocsr()
    n, labels = connected_components(graph, directed=False)
    ids = np.full(date.shape, -1, dtype='int32')
    ids[support] = labels
    sizes = np.bincount(labels, minlength=n)
    return ids, sizes


def select(year, burn, forest, typ, npp, coverage, inside):
    steps = []
    present = inside & (layer(burn, 'BurnFrac', year) >= 65)
    steps.append(('burn65', present.copy()))
    years = [year-1, *range(year+1, year+6)]
    present &= layer(forest,'ForestFrac',year-1) >= 80
    steps.append(('forest80', present.copy()))
    dom = np.zeros(burn.shape, dtype='uint8')
    for code,name in TYPES.items():
        share = layer(typ[code], f'{name}_fraction', year-1)
        dom[share >= 80] = code
    present &= dom != 0
    steps.append(('type80', present.copy()))
    for y in years[1:]:
        present &= layer(burn, 'BurnFrac', y) == 0
    steps.append(('no_detected_reburn', present.copy()))
    for y in years:
        present &= (layer(npp,'Npp',y)>0) & (layer(coverage,'NppCovForest',y)>=90)
    steps.append(('npp_complete', present.copy()))
    return dom, steps


def run(last_year):
    OUT.mkdir(exist_ok=True)
    from contextlib import ExitStack
    with ExitStack() as ctx:
        burn=ctx.enter_context(rasterio.open(GRID/'1km_burn_frac.tif'))
        native=ctx.enter_context(rasterio.open(OLD/'11_gee/burn_500m.tif'))
        forest=ctx.enter_context(rasterio.open(GRID/'1km_forest_frac.tif'))
        typ={code:ctx.enter_context(rasterio.open(GRID/f'1km_f{code}.tif')) for code in TYPES}
        npp=ctx.enter_context(rasterio.open(V10/'02_p0_support/1km_npp_targetforest.tif'))
        cov=ctx.enter_context(rasterio.open(GRID/'1km_nppcov_forest.tif'))
        country=ctx.enter_context(rasterio.open(GRID/'1km_country.tif')).read(1)
        inside=footprint(burn) & (country>0)
        t=burn.transform
        audits, all_events = [], []
        for y in range(2003,last_year+1):
            dom, steps=select(y,burn,forest,typ,npp,cov,inside)
            eligible=steps[-1][1]
            r,c=np.nonzero(eligible)
            b=layer(burn,'BurnFrac',y)
            dates=np.zeros(burn.shape,dtype='uint16')
            day=rd(native,f'BurnDate_{y}')
            reproject(day, dates, src_transform=native.transform, src_crs=native.crs, src_nodata=65535,
                      dst_transform=burn.transform, dst_crs=burn.crs, dst_nodata=0, resampling=Resampling.max)
            dates[dates>366]=0
            ids,sizes=fire_components(dates,b>0,inside)
            valid=ids[r,c]>=0
            r,c=r[valid],c[valid]
            if not valid.all():
                print(y,'no usable burn date for',int((~valid).sum()),'candidate cells',flush=True)
            lon=t.c+(c+.5)*t.a; lat=t.f+(r+.5)*t.e
            out=pd.DataFrame(dict(fire_year=y,cell_row=r,cell_col=c,forest_type_pre=dom[r,c],day=dates[r,c],
                                  cluster=ids[r,c],cluster_cells=sizes[ids[r,c]],country_code=country[r,c],
                                  burn_pct=b[r,c],lon=lon,lat=lat))
            out['fire_id']=[f'{y}_{v}' for v in out.cluster]
            out['event_id']=[f'{y}_{a}_{b}' for a,b in zip(r,c)]
            out['block']=[f'{a}:{b}' for a,b in zip(np.floor(lat).astype(int),np.floor(lon).astype(int))]
            all_events.append(out)
            audits.extend(dict(fire_year=y,criterion=key,cells=int(m.sum())) for key,m in steps)
            audits.append(dict(fire_year=y,criterion='event75',cells=int((out.burn_pct>=75).sum())))
            print(y,'eligible 75/65',int((out.burn_pct>=75).sum()),len(out),'fire groups',out.fire_id.nunique(),flush=True)
        result=pd.concat(all_events,ignore_index=True)
        assert not result.duplicated('event_id').any()
        result.to_parquet(OUT/'event_inventory.parquet',index=False)
        pd.DataFrame(audits).to_csv(OUT/'screening_cascade.csv',index=False)
        for threshold in (75,65):
            d=result[result.burn_pct>=threshold]
            q=(d.groupby(['fire_year','forest_type_pre']).agg(cell_years=('event_id','size'),
                   fires=('fire_id','nunique'),blocks=('block','nunique')).reset_index())
            q.to_csv(OUT/f'inventory_{threshold}_by_year_and_type.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--last-year',type=int,default=2017,choices=range(2017,2021))
    run(p.parse_args().last_year)
