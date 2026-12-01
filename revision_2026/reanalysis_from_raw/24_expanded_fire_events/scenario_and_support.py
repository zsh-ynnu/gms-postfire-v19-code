"""Check climate coverage and, after validation, run fixed-fire projections."""
import argparse
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
import rasterio

from rebuild_events import CLIMATE, GRID, OUT, RAW, REGIONAL, TYPES, V10


WORLDS=['baseline']+[f'{t}_ssp{s}' for t in (2060,2100) for s in (126,370,585)]
V9WORK=RAW.parent/'v9_work'
sys.path.insert(0,str(V9WORK))
import regional_rri_v9 as regional


def read_climate(world,r,c,grid):
    with rasterio.open(CLIMATE/'baseline_18.tif') as ref:
        names=ref.descriptions
    return regional.load_predictors(CLIMATE/f'{world}_18.tif',names,r,c,grid)


def climate_support():
    sites=pd.read_parquet(OUT/'training_sites.parquet')
    with rasterio.open(REGIONAL) as reference, rasterio.open(CLIMATE/'baseline_18.tif') as clim:
        r,c=np.nonzero(reference.read_masks(1)>0)
        grid=reference.crs,reference.transform,reference.shape
        names=list(clim.descriptions)
        transform=reference.transform
    latitude=transform.f+(r+.5)*transform.e
    w=np.cos(np.deg2rad(latitude))
    zones={'All':np.ones(len(r),dtype=bool),'North':latitude>=20,'South':latitude<12,
           'Central':(latitude>=12)&(latitude<20)}
    original=pd.read_parquet(V10/'02_p0_support/train_1km_v2.parquet',columns=names+['cell_row','cell_col'])
    ranges={}
    for model,table in [('v10',original),('expanded',sites)]:
        d=table.drop_duplicates(['cell_row','cell_col'])[names].to_numpy()
        ranges[model]=(np.nanmin(d,axis=0),np.nanmax(d,axis=0))
    rows=[]
    for world in WORLDS:
        data=read_climate(world,r,c,grid)
        assert np.isfinite(data).all()
        for model,(mn,mx) in ranges.items():
            count=((data<mn)|(data>mx)).sum(axis=1)
            for zone,mask in zones.items():
                rows.append(dict(world=world,training=model,zone=zone,cells=int(mask.sum()),
                                 outside_any_predictor_area_pct=100*np.average(count[mask]>0,weights=w[mask]),
                                 outside_at_least_3_predictors_area_pct=100*np.average(count[mask]>=3,weights=w[mask])))
    pd.DataFrame(rows).to_csv(OUT/'climate_range_coverage.csv',index=False)
    print('climate-range diagnostic complete',flush=True)


def event_runs(model):
    events=pd.read_parquet(OUT/'sampled_events.parquet')
    sites=pd.read_parquet(OUT/'training_sites.parquet')
    sites=sites[sites.event_id.isin(events.event_id[events.matched])].copy()
    r,c=sites.cell_row.to_numpy(),sites.cell_col.to_numpy()
    with rasterio.open(CLIMATE/'baseline_18.tif') as src:
        grid=src.crs,src.transform,src.shape
        cli=list(src.descriptions)
    static=sites[[v for v in model['feats_pre'] if v not in cli]].to_numpy('float32')
    keep=np.ones(len(r),dtype=bool)
    xlist=[]
    for world in WORLDS:
        x=read_climate(world,r,c,grid)
        keep&=np.isfinite(x).all(axis=1)
        xlist.append(x)
    sites=sites[keep].copy()
    good=sites.groupby('event_id').fire_status.nunique()
    valid_ids=set(good[good==2].index)
    q=sites.event_id.isin(valid_ids).to_numpy()
    sites=sites[q].reset_index(drop=True)
    suff=sites.fire_status.to_numpy('float32')
    results=[]
    for world,cl in zip(WORLDS,xlist):
        x=np.column_stack([cl[keep][q],static[keep][q]])
        deno=model['pre'].predict(x)
        assert (deno>0).all()
        npp=np.empty((len(x),5),dtype='float64')
        for i in range(5):
            npp[:,i]=model['post'].predict(np.column_stack([x,np.full(len(x),i+1,dtype='float32'),suff]))
        z=sites[['event_id','site_id','fire_id','forest_type_pre','fire_status','block','weight']].copy()
        z['world']=world; z['npp_pre']=deno; z['rri5']=100*npp.mean(axis=1)/deno
        results.append(z)
        print('matched-site prediction',world,len(z),flush=True)
    run=pd.concat(results,ignore_index=True)
    run.to_parquet(OUT/'matched_site_projections.parquet',index=False)
    run['weighted_rri']=run.rri5*run.weight
    keys=['event_id','fire_id','forest_type_pre','block','world','fire_status']
    b=run.groupby(keys)[['weighted_rri','weight']].sum()
    w=(b.weighted_rri/b.weight).unstack(['world','fire_status'])
    quantities=[]
    for world in WORLDS:
        burned=w[(world,1)]; control=w[(world,0)]
        dx=burned-w[('baseline',1)]; dy=control-w[('baseline',0)]
        data=pd.DataFrame(dict(burned_rri=burned,control_index=control,burned_change=dx,
                               control_change=dy,net_change=dx-dy)).reset_index()
        data['world']=world
        quantities.append(data)
    both=pd.concat(quantities,ignore_index=True)
    both.to_parquet(OUT/'paired_scenario_values.parquet',index=False)
    metrics=['burned_rri','control_index','burned_change','control_change','net_change']
    summaries=[]
    rng=np.random.default_rng(20261127)
    for (world,code),t in both.groupby(['world','forest_type_pre']):
        fire=t.groupby('fire_id')
        v=fire[metrics].mean()
        # Assign the fire to the deterministic first block in its footprint for resampling.
        g=fire.block.min().reindex(v.index)
        blocks, ids=np.unique(g,return_inverse=True)
        repetitions=rng.multinomial(len(blocks),np.ones(len(blocks))/len(blocks),size=2000)
        counts=np.bincount(ids)
        for name in metrics:
            s=np.bincount(ids,weights=v[name])
            lo,hi=np.quantile((repetitions@s)/(repetitions@counts),[.025,.975])
            summaries.append(dict(world=world,type=TYPES[code],metric=name,estimate_pp=v[name].mean(),
                                  low=lo,high=hi,events=len(t),fire_groups=t.fire_id.nunique(),blocks=len(blocks)))
    pd.DataFrame(summaries).to_csv(OUT/'paired_scenario_summary.csv',index=False)


def run_projection():
    decision=json.loads((OUT/'decision.json').read_text(encoding='utf-8'))
    if not decision['gate_passed']:
        print('Historical-validation criteria not met. No official replacement forecast.',flush=True)
        return
    path=OUT/'expanded_model.joblib'
    model=joblib.load(path)
    for feature in ('pre','post'): model[feature].set_params(n_jobs=20)
    event_runs(model)
    del model
    regional.FIT=path
    regional.OUT=OUT/'regional_projection'
    def new_hash():
        with path.open('rb') as fp: return hashlib.file_digest(fp,'sha256').hexdigest()
    regional.fit_hash=new_hash
    regional.main()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('support','project'))
    options=parser.parse_args()
    if options.mode=='support': climate_support()
    else: run_projection()
