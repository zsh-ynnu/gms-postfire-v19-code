"""Match expanded historical fires and assemble aligned observed NPP panels."""
import argparse
from contextlib import ExitStack
from functools import lru_cache

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

from rebuild_events import CLIMATE, GRID, OUT, TYPES, V10, layer, footprint


def sphere(lon, lat):
    lon,lat=np.deg2rad(lon),np.deg2rad(lat)
    return np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))


def select_within_fire(events, maximum):
    positions = []
    for _,g in events.groupby(['fire_id','forest_type_pre'],sort=False):
        xyz=sphere(g.lon.to_numpy(),g.lat.to_numpy())
        if len(xyz)<=maximum:
            positions.extend(g.index)
            continue
        selected=[int(np.argmin(np.linalg.norm(xyz-xyz.mean(axis=0),axis=1)))]
        distance=np.linalg.norm(xyz-xyz[selected[0]],axis=1)
        for _ in range(1,maximum):
            i=int(np.argmax(distance)); selected.append(i)
            np.minimum(distance,np.linalg.norm(xyz-xyz[i],axis=1),out=distance)
        positions.extend(g.index[selected])
    return events.loc[positions].reset_index(drop=True)


def run(threshold, maximum, destination, matching_only):
    destination.mkdir(exist_ok=True)
    inventory=pd.read_parquet(OUT/'event_inventory.parquet')
    current=inventory[inventory.burn_pct>=threshold].copy()
    events=select_within_fire(current,maximum)
    print('event representation',len(current),'eligible ->',len(events),'selected',flush=True)
    with ExitStack() as ctx:
        def op(p): return ctx.enter_context(rasterio.open(p))
        sources={'BurnFrac':op(GRID/'1km_burn_frac.tif'),'ForestFrac':op(GRID/'1km_forest_frac.tif'),
                 'Npp':op(V10/'02_p0_support/1km_npp_targetforest.tif'),'NppCovForest':op(GRID/'1km_nppcov_forest.tif')}
        for code,k in TYPES.items():
            sources[f'{k}_fraction']=op(GRID/f'1km_f{code}.tif')
        country=op(GRID/'1km_country.tif').read(1)
        grid=sources['BurnFrac']; tr=grid.transform
        lon=tr.c+(np.arange(grid.width)+.5)*tr.a
        lat=tr.f+(np.arange(grid.height)+.5)*tr.e
        block_grid=(np.floor(lat).astype(int)*256)[:,None]+np.floor(lon).astype(int)[None,:]
        shape=grid.shape
        inside=footprint(grid) & (country>0)
        @lru_cache(maxsize=56)
        def arr(name,yr): return layer(sources[name],name,yr)
        st=op(GRID/'1km_static.tif'); cl=op(CLIMATE/'baseline_18.tif')
        names=[*cl.descriptions,*st.descriptions]
        assert len(names)==30 and len(set(names))==30
        elev=st.read(st.descriptions.index('elev')+1); slope=st.read(st.descriptions.index('slope')+1)
        # Baseline completeness is determined before matching and held fixed.
        complete=inside.copy()
        for src in (cl,st):
            for i in range(1,src.count+1):
                v=src.read(i,masked=True)
                complete &= ~np.ma.getmaskarray(v) & np.isfinite(v.data)
        rows = []
        rr0=events.cell_row.to_numpy(); cc0=events.cell_col.to_numpy()
        events['baseline_inputs_complete']=complete[rr0,cc0]
        for yr, ev in events.groupby('fire_year',sort=True):
            ev=ev[ev.baseline_inputs_complete]
            years=[yr-1,*range(yr+1,yr+6)]
            allowed=complete & (arr('ForestFrac',yr-1)>=80)
            for fire_year in range(yr-2,yr+6):
                allowed &= arr('BurnFrac',fire_year)==0
            for y in years:
                allowed &= (arr('Npp',y)>0) & (arr('NppCovForest',y)>=90)
            # One pre-treatment matching year, Y-2, is available for every fire year.
            pre=arr('Npp',yr-2)
            allowed &= pre>0
            matches_before=len(rows)
            for code,name in TYPES.items():
                sub=ev[ev.forest_type_pre==code]
                if sub.empty: continue
                ri,ci=np.nonzero(allowed & (arr(f'{name}_fraction',yr-1)>=80))
                if len(ri)==0: continue
                site_xyz=sphere(lon[ci],lat[ri]); tree=cKDTree(site_xyz)
                queries=sphere(sub.lon.to_numpy(),sub.lat.to_numpy())
                matches=tree.query_ball_point(queries,2*np.sin(20/(2*6371.0)), workers=4)
                for row, xyz, nearby in zip(sub.itertuples(),queries,matches):
                    r,c=row.cell_row,row.cell_col
                    pv=float(pre[r,c]); vv=np.asarray(nearby,dtype='int32')
                    if not len(vv) or pv<=0: continue
                    r1,c1=ri[vv],ci[vv]
                    dd=2*6371*np.arcsin(np.clip(np.linalg.norm(site_xyz[vv]-xyz,axis=1)/2,0,1))
                    de=np.abs(elev[r1,c1]-elev[r,c]); ds=np.abs(slope[r1,c1]-slope[r,c]); dn=np.abs(pre[r1,c1]/pv-1)
                    ok=((dd>=1) & (country[r1,c1]==row.country_code) & (block_grid[r1,c1]==block_grid[r,c])
                        & (de<=200) & (ds<=5) & (dn<=.20))
                    if not ok.any(): continue
                    score=(dd/20)**2+(de/200)**2+(ds/5)**2+(dn/.2)**2
                    ix=np.flatnonzero(ok)
                    best=ix[np.lexsort((c1[ix],r1[ix],score[ix]))[:5]]
                    weight=1/len(best)
                    for k in best:
                        rows.append(dict(event_id=row.event_id,cell_row=int(r1[k]),cell_col=int(c1[k]),
                                         weight=weight,distance_km=dd[k],elevation_delta=de[k],slope_delta=ds[k],
                                         npp_relative_difference=dn[k]))
            print(yr,'fires sampled',ev.fire_id.nunique(),'events sampled',len(ev),'control rows',len(rows)-matches_before,flush=True)
        controls=pd.DataFrame(rows)
        assert np.allclose(controls.groupby('event_id').weight.sum(),1)
        events['matched']=events.event_id.isin(controls.event_id)
        events.to_parquet(destination/'sampled_events.parquet',index=False)
        controls.to_parquet(destination/'matched_controls.parquet',index=False)
        coverage=(events.groupby(['fire_year','forest_type_pre','matched']).agg(events=('event_id','size'),fires=('fire_id','nunique'),blocks=('block','nunique')).reset_index())
        coverage.to_csv(destination/'matching_coverage.csv',index=False)
        if not matching_only:
            make_training(events[events.baseline_inputs_complete],controls,arr,cl,st,names,destination)


def make_training(events, controls, arr, climate, static, names, destination):
    meta=['event_id','fire_id','fire_year','block','forest_type_pre']
    treatment=events[meta+['cell_row','cell_col']].copy()
    treatment['fire_status']=1; treatment['weight']=1.
    unt=controls.merge(events[meta],on='event_id',validate='many_to_one')
    unt['fire_status']=0
    sites=pd.concat([treatment,unt[treatment.columns]],ignore_index=True)
    sites['site_id']=sites.event_id+'_'+sites.fire_status.astype(str)+'_'+sites.cell_row.astype(str)+'_'+sites.cell_col.astype(str)
    assert sites.site_id.is_unique
    # Scale each site's total training weight by the number of cells sampled in its fire.
    sites['cluster_weight']=sites.fire_id.map(1/events.groupby('fire_id').event_id.size())
    rr=sites.cell_row.to_numpy(); cc=sites.cell_col.to_numpy()
    matrices=[]
    for src in (climate,static):
        for i in range(1,src.count+1): matrices.append(src.read(i)[rr,cc])
    for n,v in zip(names,matrices): sites[n]=v.astype('float32')
    sites.to_parquet(destination/'training_sites.parquet',index=False)
    frame=[]
    for yr, group in sites.groupby('fire_year',sort=True):
        rr=group.cell_row.to_numpy(); cc=group.cell_col.to_numpy()
        for offset in [-1,1,2,3,4,5]:
            g=group.copy()
            npp=arr('Npp',yr+offset)[rr,cc]
            assert (npp>0).all()
            g['observed_npp']=npp.astype('float32')*np.float32(.0001)
            g['offset']=offset
            g['sample_weight']=g.weight*g.cluster_weight/(1 if offset==-1 else 5)
            frame.append(g)
    concatenated=pd.concat(frame,ignore_index=True)
    concatenated.to_parquet(destination/'training_long.parquet',index=False)
    print('expanded training',len(events),'burn records',len(controls),'controls',len(concatenated),'year-stage observations',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--threshold',type=int,choices=(65,75),default=75)
    p.add_argument('--max-per-fire-type',type=int,default=3)
    p.add_argument('--matching-only',action='store_true')
    a=p.parse_args()
    target=OUT if a.threshold==75 else OUT/'threshold_65'
    run(a.threshold,a.max_per_fire_type,target,a.matching_only)
