"""Fetch NASA POWER monthly temperature and rainfall and aggregate annual anomalies."""
from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import itertools
import json
import time

import numpy as np
import pandas as pd
import requests

from rebuild_events import OUT


CACHE=OUT/'power_monthly'
VARS=('T2M','PRECTOTCORR')
START,END=1981,2022
LON=[(90,98),(98,106),(106,112)]
LAT=[(4,12),(12,20),(20,28),(28,34)]
URL='https://power.larc.nasa.gov/api/temporal/monthly/regional'


def fetch(query):
    var,(west,east),(south,north)=query
    results=CACHE/f'{var}_{west}_{south}.json'
    if not results.exists():
        parameters={'parameters':var,'community':'AG','longitude-min':west,'longitude-max':east,
                    'latitude-min':south,'latitude-max':north,'start':START,'end':END,'format':'JSON'}
        session=requests.Session()
        session.trust_env=False
        for retry in range(3):
            try:
                response=session.get(URL,params=parameters,timeout=(12,70))
                response.raise_for_status()
                value=response.json()
                assert value.get('features'), f'No {var} data for {west}/{south}'
                temporary=results.with_suffix('.part')
                temporary.write_bytes(response.content)
                temporary.replace(results)
                print('downloaded',var,west,south,len(value['features']),flush=True)
                break
            except (requests.RequestException, ValueError) as e:
                if retry==2: raise RuntimeError(f'POWER retrieval failed for {var}/{west}/{south}') from e
                time.sleep(2+3*retry)
    response=json.loads(results.read_text(encoding='utf-8'))
    present=[]
    unit=response['parameters'][var]['units']
    for entry in response['features']:
        lon,lat,*_=entry['geometry']['coordinates']
        values=entry['properties']['parameter'][var]
        for year in range(START,END+1):
            x=[values[f'{year}{m:02d}'] for m in range(1,13)]
            if min(x)<=-998:
                continue
            length=[monthrange(year,m)[1] for m in range(1,13)]
            annual=np.average(x,weights=length) if var=='T2M' else np.dot(x,length)
            present.append((lat,lon,year,var,annual,unit))
    return present


def main():
    CACHE.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(itertools.chain.from_iterable(pool.map(fetch,itertools.product(VARS,LON,LAT))))
    output=pd.DataFrame(rows,columns=['lat','lon','year','variable','annual','monthly_unit'])
    assert set(output[output.variable=='PRECTOTCORR'].monthly_unit)=={'mm/day'}
    assert set(output[output.variable=='T2M'].monthly_unit)=={'C'}
    key=['lon','lat','year','variable']
    assert output.groupby(key).annual.nunique().max()==1
    table=output.drop_duplicates(key).pivot(index=['lon','lat','year'],columns='variable',values='annual').dropna().reset_index()
    base=table[table.year<=2010].groupby(['lon','lat']).agg(t=('T2M','mean'),p=('PRECTOTCORR','mean'),years=('year','nunique'))
    base=base[base.years==30]
    table=table.merge(base,left_on=['lon','lat'],right_index=True,validate='many_to_one')
    table['temperature_anomaly_c']=table.T2M-table.t
    table['precipitation_anomaly_pct']=100*(table.PRECTOTCORR/table.p-1)
    end=table[table.year>=2002].copy()
    end.to_parquet(OUT/'historical_weather_annual.parquet',index=False)
    print('complete annual coarse-grid records',len(end),'days-weighted temperature and precipitation',flush=True)


if __name__=='__main__': main()
