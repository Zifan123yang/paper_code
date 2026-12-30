"""Align legitimate raw daily market / release / sentiment CSVs by previous origin.
Input market: date,close_cny_per_gram,open,high,low,volume,open_interest (one row/trading day).
Input releases: feature,available_date,value (long format; true information availability).
  For all external columns specified in EXTERNAL. Include valid warm-up releases or observations.
Input sentiment: date,sentiment,directional_volatility,consistency.
Input dates must be in one consistent local daily convention. Foreign close availability
should already reflect time zone and release calendars, never merely reference period.
"""
import argparse
from pathlib import Path
import pandas as pd,numpy as np
from schema import MARKET,SENT,FEATURES,TARGET,validate
EXTERNAL=['silver_futures','gold_reserves_usd_100m','gdp_100m_cny','wti_spot_usd','us10y_yield','usd_index','manufacturing_pmi','spot_gold_usd','sp500','gold_demand_tonnes','gold_supply_tonnes']
def align(market,releases,sentiment,out,kind,train_start,train_end,val_end,test_end):
    x=pd.read_csv(market,parse_dates=['date']).sort_values('date').set_index('date')
    if not x.index.is_unique:raise ValueError('Market calendar duplicates')
    a=pd.DataFrame(index=x.index);a[TARGET]=x[TARGET];a['origin_date']=pd.Series(x.index,index=x.index).shift()
    for r,k in [(TARGET,'close'),('open','open'),('high','high'),('low','low'),('volume','volume'),('open_interest','open_interest')]:a[k+'_lag1']=x[r].shift()
    c=x[TARGET];d=c.diff();s=d.clip(lower=0).ewm(alpha=1/12,adjust=False,min_periods=12).mean();v=-d.clip(upper=0).ewm(alpha=1/12,adjust=False,min_periods=12).mean()
    a['sma30_lag1']=c.rolling(30).mean().shift();a['rsi12_lag1']=(100-100/(1+s/v)).mask((s==0)&(v==0),50).shift()
    ma=c.ewm(span=12,adjust=False,min_periods=12).mean()-c.ewm(span=26,adjust=False,min_periods=26).mean()
    a['macd_hist_lag1']=(ma-ma.ewm(span=9,adjust=False,min_periods=9).mean()).shift();a['obv_lag1']=(np.sign(d.fillna(0))*x.volume).cumsum().shift()
    a=a.dropna(subset=['origin_date']).reset_index()
    r=pd.read_csv(releases,parse_dates=['available_date'])
    if 'silver_spot_usd' in r.feature.values and 'silver_futures' not in r.feature.values:

        r.loc[r.feature=='silver_spot_usd','feature']='silver_futures';a['silver_source_type']='spot'
    else:a['silver_source_type']='futures_or_user_declared'
    for f in EXTERNAL:
        t=r[r.feature.eq(f)][['available_date','value']].rename(columns={'available_date':f+'_available_date','value':f}).sort_values(f+'_available_date')
        if t.empty or t[f+'_available_date'].duplicated().any():raise ValueError(f'Missing or duplicate releases: {f}')
        a=pd.merge_asof(a.sort_values('origin_date'),t,left_on='origin_date',right_on=f+'_available_date',direction='backward')
    s=pd.read_csv(sentiment,parse_dates=['date']).rename(columns=dict(zip(['date','sentiment','directional_volatility','consistency'],['sentiment_observation_date',*SENT])))

    a=pd.merge_asof(a.sort_values('origin_date'),s[['sentiment_observation_date',*SENT]].sort_values('sentiment_observation_date'),left_on='origin_date',right_on='sentiment_observation_date',direction='backward')
    a['split']='history'
    a.loc[a.date.between(train_start,train_end),'split']='train'
    a.loc[a.date.gt(train_end)&a.date.le(val_end),'split']='validation'
    a.loc[a.date.gt(val_end)&a.date.le(test_end),'split']='test'
    h=a[a.date.lt(train_start)].tail(19)
    a=pd.concat([h,a[a.date.between(train_start,test_end)]],ignore_index=True)
    a['data_kind']=kind
    validate(a,kind)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    a.to_csv(out,index=False,float_format='%.12g')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--market',type=Path,required=True);p.add_argument('--releases',type=Path,required=True);p.add_argument('--sentiment',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data-kind',choices=['public_proxy','author_data'],required=True);p.add_argument('--train-start',default='2018-01-02');p.add_argument('--train-end',default='2022-12-30');p.add_argument('--val-end',default='2023-12-29');p.add_argument('--test-end',default='2025-08-26');a=p.parse_args();align(a.market,a.releases,a.sentiment,a.out,a.data_kind,a.train_start,a.train_end,a.val_end,a.test_end)
