"""Summarize climate layers, RRI change and matched event predictions for v10."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import rasterio

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK.parent / 'v9_work' / 'regional'))
from burn_history_rri import REGIONAL, PREDICTIONS, RUN22

RUN = RUN22.parent / '23_three_forest_review_followup' / 'run_20261126'
OUT = WORK.parent / 'deliverables_v10' / 'source_data'
WORLDS = ['baseline'] + [f'{t}_ssp{s}' for t in (2060, 2100) for s in (126, 370, 585)]
TYPES = {2: 'EBF', 4: 'DBF', 5: 'MF'}


def grid_stats():
    with rasterio.open(PREDICTIONS) as grid:
        forest = grid.read_masks(1) > 0
        row, _ = np.nonzero(forest)
        lat = grid.transform.f + (row + .5) * grid.transform.e
        half = abs(grid.transform.e) / 2
        area = (6371.007181 ** 2 * np.deg2rad(grid.transform.a)
                * (np.sin(np.deg2rad(lat + half)) - np.sin(np.deg2rad(lat - half))))
        zones = dict(All=np.ones(len(area), dtype=bool), North=lat >= 20,
                     Central=(lat >= 12) & (lat < 20), South=lat < 12)
        cl, rri, time = [], [], []
        for index, world in enumerate(WORLDS, start=1):
            with rasterio.open(RUN22 / '01_climate' / 'stacks' / f'{world}_18.tif') as src:
                assert (src.shape, src.transform, src.crs) == (grid.shape, grid.transform, grid.crs)
                data = np.array([src.read(src.descriptions.index(n) + 1)[forest] for n in ('bio1', 'bio12')], dtype=float)
                assert np.isfinite(data).all()
            values = grid.read(index)[forest]
            anchor = data if index == 1 else anchor
            for name, mask in zones.items():
                t, p = np.average(data[:, mask], weights=area[mask], axis=1)
                t0, p0 = np.average(anchor[:, mask], weights=area[mask], axis=1)
                cl.append(dict(world=world, zone=name, cells=int(mask.sum()), area_km2=area[mask].sum(),
                               temperature_c=t, precipitation_mm=p, delta_temp_c=t-t0,
                               delta_precip_mm=p-p0, delta_precip_pct=100*(p/p0-1)))
                q10, q50, q90 = np.quantile(values[mask], [.1, .5, .9])
                rri.append(dict(world=world, zone=name, q10=q10, median=q50, q90=q90,
                                mean_rri=values[mask].astype(float).mean()))
            if world.startswith('2100'):
                comparison = grid.read(index + 6)[forest].astype(float) - grid.read(index + 3)[forest].astype(float)
                for name, mask in zones.items():
                    a, v = area[mask], comparison[mask]
                    time.append(dict(ssp=world.split('_')[1], zone=name, mean_late_minus_mid_pp=v.mean(),
                                     area_late_below_mid_pct=100*a[v < 0].sum()/a.sum()))
        pd.DataFrame(cl).to_csv(OUT / 'grid_climate.csv', index=False)
        pd.DataFrame(rri).to_csv(OUT / 'grid_rri_distribution.csv', index=False)
        pd.DataFrame(time).to_csv(OUT / 'grid_period_contrasts.csv', index=False)


def performance():
    cv = pd.read_parquet(RUN / '03_p0_scale' / 'holdout_predictions_1km_v2.parquet')
    assert set(cv.offset) == {1, 2, 3, 4, 5}
    rows = []
    for name, group in [('All sites', cv), ('Burned sites', cv[cv.fire_status == 1])]:
        for off in [-1, 1, 2, 3, 4, 5]:
            if off == -1:
                x = group.drop_duplicates('site_id')
                obs, pred = x.npp_pre_obs.to_numpy(), x.npp_pre_hat.to_numpy()
            else:
                x = group[group.offset == off]
                obs, pred = x.npp_obs.to_numpy(), x.npp_hat.to_numpy()
            assert np.isfinite(obs).all() and np.isfinite(pred).all()
            rows.append(dict(group=name, offset=off, n=len(x), observed_mean=obs.mean(),
                             predicted_mean=pred.mean(), rmse=np.mean((pred-obs)**2)**.5,
                             r2=1-np.sum((pred-obs)**2)/np.sum((obs-obs.mean())**2)))
    pd.DataFrame(rows).to_csv(OUT / 'historical_npp_holdout.csv', index=False)


def event_data():
    events = pd.read_csv(RUN / '04_p0_pairs' / 'paired_events_v2.csv')
    assert events.forest_type_pre.value_counts().to_dict() == {2: 660, 5: 427, 4: 70}
    site = pd.read_parquet(RUN / '04_p0_pairs' / 'site_rri_1km_v2.parquet')
    sub = site[(site.fire_status == 1) & site.event_id.isin(events.event_id)].copy()
    assert len(sub) == len(events) * len(WORLDS)
    sub['type'] = sub.forest_type_pre.map(TYPES)
    sub.groupby(['type', 'world'])[[f'rri_y{k}' for k in range(1,6)]].mean().to_csv(OUT / 'burned_event_annual.csv')

    severity = pd.read_parquet(RUN / '07_p2_fire_severity' / 'dnbr_event_panel_mcd43.parquet')
    assert len(severity) == 1380 and severity.dnbr.notna().all()
    severity[['cohort', 'forest_type_pre', 'dnbr']].to_csv(OUT / 'fire_severity.csv', index=False)
    severity.groupby('cohort').dnbr.agg(['size', 'median']).to_csv(OUT / 'fire_severity_by_cohort.csv')

    # Each bootstrap draw resamples the same spatial groups for both types.
    rng = np.random.default_rng(20261127)
    blocks = np.sort(events.block_group.unique())
    weights = rng.multinomial(len(blocks), np.ones(len(blocks))/len(blocks), size=2000)
    contrast = []
    for world in WORLDS[1:]:
        replicates, point = {}, {}
        for ft, name in TYPES.items():
            y = events[events.forest_type_pre == ft]
            effect = y['net_'+world]
            block = y.groupby('block_group')['net_'+world].agg(['sum','size']).reindex(blocks, fill_value=0)
            denominators = weights @ block['size']
            assert (denominators > 0).all()
            replicates[name] = (weights @ block['sum'])/denominators
            point[name] = effect.mean()
        for a, b in [('DBF','EBF'), ('DBF','MF'), ('MF','EBF')]:
            lo, hi = np.quantile(replicates[a]-replicates[b], [.025,.975])
            contrast.append(dict(world=world, contrast=f'{a} - {b}', difference_pp=point[a]-point[b], lo=lo, hi=hi))
    pd.DataFrame(contrast).to_csv(OUT / 'forest_type_net_contrasts.csv', index=False)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    grid_stats()
    performance()
    event_data()
