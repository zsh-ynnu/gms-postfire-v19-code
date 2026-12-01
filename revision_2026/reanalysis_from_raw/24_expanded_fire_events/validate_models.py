"""Compare v10, expanded RF and fire-indicator ablation on identical holdouts."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import rasterio
from sklearn.ensemble import RandomForestRegressor
from scipy.spatial import cKDTree

from rebuild_events import OLD, OUT, V10, GRID, TYPES
from match_and_prepare import sphere

sys.path.insert(0,str(OLD/'scripts'))
from fit_models import BIOS, STATIC, SEED


PRE=BIOS+STATIC
POST=PRE+['offset','fire_status']
STAGES=['year1','years1to5']
MODELS=['v10_recipe','expanded','expanded_no_fire']


def blocks(frame, t):
    lat=np.floor(t.f+(frame.cell_row.to_numpy()+.5)*t.e).astype(int).astype(str)
    lon=np.floor(t.c+(frame.cell_col.to_numpy()+.5)*t.a).astype(int).astype(str)
    return np.char.add(np.char.add(lat,':'),lon)


def site_set(frame):
    return frame[['cell_row','cell_col']].drop_duplicates()


def without_test_geography(train, ref, split, t, held_blocks):
    if split=='space':
        overlap=np.isin(blocks(train,t),list(held_blocks))
        # Keep a 5 km guard band around both burned sites and their controls.
        loc=site_set(ref)
        q=site_set(train)
        def xy(d): return sphere(t.c+(d.cell_col.to_numpy()+.5)*t.a,t.f+(d.cell_row.to_numpy()+.5)*t.e)
        d,_=cKDTree(xy(loc)).query(xy(q),workers=4)
        near=set(zip(q.cell_row[d<2*np.sin(5/(2*6371))],q.cell_col[d<2*np.sin(5/(2*6371))]))
        overlap |= np.fromiter(((r,c) in near for r,c in zip(train.cell_row,train.cell_col)),bool,len(train))
    else:
        loc=set(map(tuple,site_set(ref).to_numpy()))
        overlap=np.fromiter(((r,c) in loc for r,c in zip(train.cell_row,train.cell_col)),bool,len(train))
    return train[~train.event_id.isin(train.event_id[overlap])].copy()


def fit(stage_rows, features, trees, jobs):
    x=stage_rows[features].to_numpy('float32')
    y=stage_rows.observed_npp.to_numpy('float64')
    w=stage_rows.sample_weight.to_numpy('float64')
    assert np.isfinite(x).all() and np.isfinite(y).all() and (y>0).all()
    return RandomForestRegressor(n_estimators=trees,min_samples_leaf=5,max_features=1.,bootstrap=True,
                                 random_state=SEED,n_jobs=jobs).fit(x,y,sample_weight=w)


def evaluate(test, pre, post, features, pre_features=PRE):
    baseline=test[test.offset==-1].copy()
    annual=test[test.offset>0].copy()
    baseline['pre_pred']=pre.predict(baseline[pre_features].to_numpy('float32'))
    baseline['pre_obs']=baseline.observed_npp
    annual['post_pred']=post.predict(annual[features].to_numpy('float32'))
    annual=annual.merge(baseline[['site_id','pre_pred','pre_obs']],on='site_id',validate='many_to_one')
    annual['rri_pred']=100*annual.post_pred/annual.pre_pred
    annual['rri_obs']=100*annual.observed_npp/annual.pre_obs

    rows=[]
    for stage,sub in [('year1',annual[annual.offset==1]),('years1to5',annual)]:
        common=['event_id','fire_id','fire_year','block','forest_type_pre','fire_status']
        measures=['rri_pred','rri_obs']
        wa=sub[measures].mul(sub.weight,axis=0)
        agg=pd.concat([sub[common],wa,sub.weight],axis=1).groupby(common)[measures+['weight']].sum()
        agg=agg[measures].div(agg.weight,axis=0)
        w=agg.unstack('fire_status')
        assert not w.isna().any().any()
        result=w.reset_index()[common[:-1]]
        result.columns=common[:-1]
        for k in ['pred','obs']:
            result['net_'+k]=w['rri_'+k][1].to_numpy()-w['rri_'+k][0].to_numpy()
            result['burn_'+k]=w['rri_'+k][1].to_numpy()
        result['stage']=stage
        rows.append(result)
    return pd.concat(rows,ignore_index=True)


def metrics(table):
    rows=[]
    for (split,model,stage),d in table.groupby(['split','model','stage']):
        for kind,sub in [('All',d),*[(v,d[d.forest_type_pre==k]) for k,v in TYPES.items()]]:
            w=1/sub.groupby('fire_id').event_id.transform('size')
            for endpoint in ('net','burn'):
                actual=sub[endpoint+'_obs']
                error=sub[endpoint+'_pred']-actual
                if not len(error): continue
                rmse=np.sqrt(np.average(error**2,weights=w)); bias=np.average(error,weights=w)
                sd2=np.average((actual-np.average(actual,weights=w))**2,weights=w)
                rows.append(dict(split=split,model=model,stage=stage,forest=kind,endpoint=endpoint,
                                 events=len(sub),physical_fires=sub.fire_id.nunique(),blocks=sub.block.nunique(),
                                 rmse_pp=rmse,mae_pp=np.average(np.abs(error),weights=w),bias_pp=bias,
                                 r2=1-rmse**2/sd2 if sd2 else np.nan))
    return pd.DataFrame(rows)


def interval(differences, reference='expanded', comparators=('v10_recipe','expanded_no_fire')):
    # Percentile intervals resample entire spatial blocks on the common test panel.
    rng=np.random.default_rng(20261127)
    output=[]
    for (split,stage),g in differences.groupby(['split','stage']):
        ix=['block','fire_id','event_id']
        w=g.pivot(index=ix,columns='model',values=['net_pred','net_obs']).reset_index()
        true=w.net_obs[reference]
        assert np.allclose(w.net_obs.to_numpy(),true.to_numpy()[:,None])
        fire_count=w.groupby('fire_id').event_id.transform('size').to_numpy()
        ww=1/fire_count
        blk=pd.Categorical(w.block)
        n=len(blk.categories)
        draws=rng.multinomial(n,np.ones(n)/n,size=2000)
        base=np.bincount(blk.codes,weights=ww,minlength=n)
        outcomes={}
        for model in (reference,*comparators):
            squared=(w.net_pred[model]-true)**2
            group=np.bincount(blk.codes,weights=squared*ww,minlength=n)
            outcomes[model]=np.sqrt((draws@group)/(draws@base))
        for model in comparators:
            lo,hi=np.quantile(outcomes[reference]-outcomes[model],[.025,.975])
            output.append(dict(split=split,stage=stage,compare_against=model,ci_low_pp=lo,ci_high_pp=hi))
    return pd.DataFrame(output)


def run(trees,jobs):
    original=pd.read_parquet(V10/'02_p0_support/train_1km_v2.parquet')
    expanded=pd.read_parquet(OUT/'training_long.parquet')
    events=pd.read_parquet(OUT/'sampled_events.parquet')
    # Associate original burn locations with reconstructed fire IDs where that linkage exists.
    original_registry=pd.read_csv(V10/'01_p0_folds/fold_assignment_v2.csv')
    lookup=pd.read_parquet(OUT/'event_inventory.parquet',columns=['cell_row','cell_col','fire_year','fire_id','block'])
    orig_links=original_registry.merge(lookup,on=['cell_row','cell_col','fire_year'],how='left',validate='many_to_one')
    original['fire_id']=original.event_id.map(orig_links.set_index('event_id').fire_id)
    with rasterio.open(GRID/'1km_npp.tif') as src: transform=src.transform
    matched=events[events.matched]
    held_blocks={k for k in matched.block.unique() if int(hashlib.sha256(('GMS_20261127_'+k).encode()).hexdigest()[:8],16)%5==0}
    close_year=int(events.fire_year.max())
    future_holdout=set(range(close_year-2,close_year+1))
    all_predictions=[]; manifests=[]
    for split in ('space','time'):
        if split=='space':
            test_ids=matched.event_id[matched.block.isin(held_blocks)]
            excluded_fires=set(lookup.fire_id[lookup.block.isin(held_blocks)])
        else:
            test_ids=matched.event_id[matched.fire_year.isin(future_holdout)]
            excluded_fires=set(matched.fire_id[matched.fire_year.isin(future_holdout)])
        test=expanded[expanded.event_id.isin(test_ids)].copy()
        assert test.event_id.nunique()>0
        for base in (original,expanded):
            assert set(PRE).issubset(base.columns)
        for label,base in [('v10_recipe',original),('expanded',expanded)]:
            train=base[~base.fire_id.isin(excluded_fires)]
            if split=='time': train=train[~train.fire_year.isin(future_holdout)]
            train=without_test_geography(train,test,split,transform,held_blocks)
            assert not set(map(tuple,site_set(train).to_numpy())) & set(map(tuple,site_set(test).to_numpy()))
            assert not set(train.fire_id.dropna()) & set(test.fire_id)
            if split=='space': assert not set(blocks(train,transform)) & held_blocks
            print(split,label,'training observations',len(train),'test events',test.event_id.nunique(),flush=True)
            manifests.append(dict(split=split,model=label,train_rows=len(train),train_events=train.event_id.nunique(),
                                  test_events=test.event_id.nunique(),test_fires=test.fire_id.nunique(),
                                  test_blocks=test.block.nunique()))
            t0=time.monotonic()
            pre=fit(train[train.offset==-1],PRE,trees,jobs)
            print('  pre fit completed',round(time.monotonic()-t0,1),'seconds',flush=True)
            for model,features in [(label,POST)]+([('expanded_no_fire',POST[:-1])] if label=='expanded' else []):
                post=fit(train[train.offset>0],features,trees,jobs)
                print(' ',model,'post fit completed',round(time.monotonic()-t0,1),'seconds',flush=True)
                score=evaluate(test,pre,post,features)
                score['split']=split; score['model']=model
                all_predictions.append(score)
                part=pd.concat(all_predictions,ignore_index=True)
                part.to_parquet(OUT/'validation_event_predictions.parquet',index=False)
                metrics(part).to_csv(OUT/'validation_metrics_in_progress.csv',index=False)
                del post
                gc.collect()
            del train,pre
            gc.collect()
    panel=pd.concat(all_predictions,ignore_index=True)
    scores=metrics(panel)
    scores.to_csv(OUT/'validation_metrics.csv',index=False)
    intervals=interval(panel)
    intervals.to_csv(OUT/'paired_model_difference_intervals.csv',index=False)
    pd.DataFrame(manifests).to_csv(OUT/'validation_split_manifest.csv',index=False)
    key=scores[(scores.forest=='All') & (scores.endpoint=='net')].pivot(index=['split','stage'],columns='model',values='rmse_pp')
    key['better_than_v10']=key.expanded<key.v10_recipe
    key['better_than_ablation']=key.expanded<key.expanded_no_fire
    key.to_csv(OUT/'primary_validation_comparison.csv')
    gate=bool(key.better_than_v10.all() and key.better_than_ablation.all())
    data=dict(trees=trees,gate_passed=gate,temporal_fire_years=sorted(future_holdout),
              spatial_guard_km=5,comparison='Pooled event-paired first-year and five-year net RRI RMSE; each physical fire receives equal weight in each split.')
    (OUT/'decision.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
    print(key.to_string(),flush=True)
    print('VALIDATION GATE:',gate,flush=True)
    if gate:
        pre=fit(expanded[expanded.offset==-1],PRE,trees,jobs)
        post=fit(expanded[expanded.offset>0],POST,trees,jobs)
        joblib.dump(dict(pre=pre,post=post,feats_pre=PRE,feats_post=PRE+['age','fire_status']),OUT/'expanded_model.joblib')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--trees',type=int,default=500)
    parser.add_argument('--jobs',type=int,default=24)
    a=parser.parse_args()
    run(a.trees,a.jobs)
