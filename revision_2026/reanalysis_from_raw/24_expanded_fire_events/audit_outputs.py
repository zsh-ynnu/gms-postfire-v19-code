"""Reconcile historical registry, sampling counts and archived detection overlap."""
import json

import numpy as np
import pandas as pd
import rasterio

from rebuild_events import GRID, OUT, RAW, TYPES, V10


def audit():
    inventory=pd.read_parquet(OUT/'event_inventory.parquet')
    original=pd.read_csv(V10/'01_p0_folds/fold_assignment_v2.csv')
    paired_original=pd.read_csv(V10/'04_p0_pairs/paired_events_v2.csv')
    all_trains=pd.read_parquet(OUT/'training_long.parquet',columns=['site_id','event_id','offset','fire_status','sample_weight'])
    trials=[]
    for threshold,path in ((75,OUT),(65,OUT/'threshold_65')):
        selected=pd.read_parquet(path/'sampled_events.parquet')
        controls=pd.read_parquet(path/'matched_controls.parquet')
        pool=inventory[inventory.burn_pct>=threshold]
        assert controls.event_id.nunique()==selected.matched.sum()
        assert np.allclose(controls.groupby('event_id').weight.sum(),1)
        assert not controls.duplicated(['event_id','cell_row','cell_col']).any()
        for code,label in [('All','All'),*TYPES.items()]:
            choices = [d if code=='All' else d[d.forest_type_pre==code] for d in [pool,selected]]
            g,s=choices
            ready=s[s.baseline_inputs_complete]
            pairs=s[s.matched]
            assert set(pairs.event_id).issubset(ready.event_id)
            trials.append(dict(burn_threshold_pct=threshold,forest=label,candidate_cell_years=len(g),
                               candidate_fire_groups=g.fire_id.nunique(),sampled_events=len(s),
                               burn_training_events=len(ready),burn_training_fire_groups=ready.fire_id.nunique(),
                               matched_events=len(pairs),matched_fire_groups=pairs.fire_id.nunique(),
                               matched_blocks=pairs.block.nunique(),
                               controls=int(controls.event_id.isin(pairs.event_id).sum())))
        if threshold==75:
            assert len(all_trains)==6*(selected.baseline_inputs_complete.sum()+len(controls))
            assert all_trains.groupby('site_id').offset.nunique().eq(6).all()

    # Compare the rebuilt archive with the dated late candidate list at the same cell and year.
    src=pd.read_csv(RAW/'02_sample_master/sample_registry_country.csv',low_memory=False)
    src=src[src.cohort=='2013_2017'].copy()
    src['time']=pd.to_datetime(src.provided_fire_date,errors='coerce',format='mixed')
    src=src[src.time.notna()].copy()
    src['fire_year']=src.time.dt.year
    src['reference_day']=src.time.dt.dayofyear
    with rasterio.open(GRID/'1km_burn_frac.tif') as raster:
        t=raster.transform
        src['cell_row']=np.floor((src.latitude_wgs84-t.f)/t.e).astype(int)
        src['cell_col']=np.floor((src.longitude_wgs84-t.c)/t.a).astype(int)
    key=['fire_year','cell_row','cell_col']
    h=inventory[inventory.burn_pct>=75].merge(src[key+['reference_day']],on=key,how='inner')
    h['date_distance_days']=(h.day-h.reference_day).abs()
    cross=h.groupby(['fire_year','event_id','forest_type_pre','fire_id']).date_distance_days.min().reset_index()
    cross.to_csv(OUT/'late_archive_date_overlap.csv',index=False)
    print('dated late inventory overlap',len(cross),int((cross.date_distance_days<=30).sum()),flush=True)
    summary=pd.DataFrame(trials)
    summary.to_csv(OUT/'expansion_summary.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    assert len(original)==1380 and len(paired_original)==1157


if __name__=='__main__': audit()
