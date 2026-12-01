"""Hindcast sensitivity with observed NASA POWER annual weather anomalies."""
import argparse
import gc
import time

import numpy as np
import pandas as pd
import rasterio
from scipy.spatial import cKDTree

from rebuild_events import GRID, OUT
from match_and_prepare import sphere
from validate_models import PRE, POST, evaluate, fit, interval, metrics, without_test_geography


WEATHER=['temperature_anomaly_c','precipitation_anomaly_pct']


def weather_features(panel, t):
    annual=pd.read_parquet(OUT/'historical_weather_annual.parquet')
    unique_grid=annual[['lon','lat']].drop_duplicates().reset_index(drop=True)
    keys=panel[['cell_row','cell_col']].drop_duplicates().copy()
    points=sphere(t.c+(keys.cell_col.to_numpy()+.5)*t.a,t.f+(keys.cell_row.to_numpy()+.5)*t.e)
    climate=sphere(unique_grid.lon.to_numpy(),unique_grid.lat.to_numpy())
    dist,j=cKDTree(climate).query(points,workers=4)
    assert np.max(dist)*6371<60, 'Weather coverage contains a coarse-grid gap'
    keys['lon']=unique_grid.lon.to_numpy()[j]
    keys['lat']=unique_grid.lat.to_numpy()[j]
    keys['weather_distance_km']=2*6371*np.arcsin(dist/2)
    keys.to_parquet(OUT/'weather_cell_lookup.parquet',index=False)
    data=panel.merge(keys,on=['cell_row','cell_col'],validate='many_to_one')
    data['year']=data.fire_year+data.offset
    result=data.merge(annual[['lon','lat','year',*WEATHER]],on=['lon','lat','year'],how='left',validate='many_to_one')
    assert result[WEATHER].notna().all().all(), 'Weather data incomplete for some model rows'
    return result


def main(trees,jobs):
    with rasterio.open(GRID/'1km_npp.tif') as src: transform=src.transform
    panel=weather_features(pd.read_parquet(OUT/'training_long.parquet'),transform)
    control=pd.read_parquet(OUT/'validation_event_predictions.parquet')
    lookup=pd.read_parquet(OUT/'event_inventory.parquet',columns=['fire_id','block'])
    manifest=pd.read_csv(OUT/'validation_split_manifest.csv')
    outputs=[]
    for split in ('space','time'):
        d=control[(control.split==split)&(control.model=='expanded')]
        test=panel[panel.event_id.isin(d.event_id)].copy()
        held_blocks=set(d.block.unique()) if split=='space' else set()
        if split=='space':
            excluded_fires=set(lookup.fire_id[lookup.block.isin(held_blocks)])
            train=panel[~panel.fire_id.isin(excluded_fires)]
        else:
            train=panel[~panel.fire_year.isin(d.fire_year)]
        train=without_test_geography(train,test,split,transform,held_blocks)
        sizes=manifest[(manifest.split==split)&(manifest.model=='expanded')].iloc[0]
        assert len(train)==sizes.train_rows and test.event_id.nunique()==sizes.test_events
        print(split,'weather fit',len(train),'training observations',flush=True)
        t0=time.monotonic()
        pre=fit(train[train.offset==-1],PRE+WEATHER,trees,jobs)
        post=fit(train[train.offset>0],POST+WEATHER,trees,jobs)
        result=evaluate(test,pre,post,POST+WEATHER,PRE+WEATHER)
        result['split']=split; result['model']='expanded_weather'
        outputs.append(result)
        pd.concat(outputs,ignore_index=True).to_parquet(OUT/'weather_validation_event_predictions.parquet',index=False)
        print(split,'weather fit completed',round(time.monotonic()-t0,1),'seconds',flush=True)
        del train,pre,post
        gc.collect()
    combined=pd.concat([control,*outputs],ignore_index=True)
    tab=metrics(combined)
    tab.to_csv(OUT/'weather_validation_metrics.csv',index=False)
    intervals=interval(combined,reference='expanded_weather',comparators=('expanded','v10_recipe'))
    intervals.to_csv(OUT/'weather_model_difference_intervals.csv',index=False)
    key=tab[(tab.forest=='All')&(tab.endpoint=='net')].pivot(index=['split','stage'],columns='model',values='rmse_pp')
    key.to_csv(OUT/'weather_primary_comparison.csv')
    print(key.to_string(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trees',type=int,default=500)
    p.add_argument('--jobs',type=int,default=24)
    a=p.parse_args()
    main(a.trees,a.jobs)
