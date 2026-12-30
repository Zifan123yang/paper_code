"""Dataset contract. Every feature on date t must be available at prior origin."""
from pathlib import Path
import numpy as np,pandas as pd
MARKET=['close_lag1','open_lag1','low_lag1','high_lag1','silver_futures',
 'gold_reserves_usd_100m','sma30_lag1','rsi12_lag1','open_interest_lag1','gdp_100m_cny',
 'wti_spot_usd','us10y_yield','usd_index','obv_lag1','manufacturing_pmi','spot_gold_usd',
 'macd_hist_lag1','sp500','gold_demand_tonnes','gold_supply_tonnes','volume_lag1']
SENT=['sentiment_signed_lag1','sentiment_signed_volatility_lag1','sentiment_calendar_consistency_lag1']
FEATURES=MARKET+SENT
PUBLISHED={'cnn':['close_lag1','spot_gold_usd','usd_index','wti_spot_usd','sp500','volume_lag1','open_interest_lag1','rsi12_lag1','macd_hist_lag1','manufacturing_pmi'],
'dnn':['close_lag1','spot_gold_usd','usd_index','wti_spot_usd','volume_lag1','open_interest_lag1','rsi12_lag1','manufacturing_pmi']}
SEEDS=[42,2026,7,17,101,314,2718,123,999,88]
KINDS={'E_data','public_proxy','author_data'}
TARGET='close_cny_per_gram'
def validate(df,kind,market_only=False):
    if kind not in KINDS:raise ValueError(f'Unknown dataset kind: {kind}')
    if 'data_kind' not in df or set(df.data_kind.astype(str))!={kind}:
        raise ValueError('A consistent data_kind column is required.')
    provenance=[c for c in df if c!='data_kind' and (c.endswith('_data_kind') or '_is_' in c)]
    if provenance:
        raise ValueError(f'Input contains additional row-level provenance fields: {provenance}. Provide a verified single-source dataset, retaining source records separately.')
    fs=MARKET if market_only else FEATURES
    required={'date','origin_date','split',TARGET,*fs}
    if required-set(df):raise ValueError(f'Missing columns: {sorted(required-set(df))}')
    d=df.copy();d['date']=pd.to_datetime(d.date);d['origin_date']=pd.to_datetime(d.origin_date)
    if d.date.isna().any() or d.origin_date.isna().any() or d.date.duplicated().any() or not d.date.is_monotonic_increasing:raise ValueError('Dates must be unique and increasing.')
    if not (d.origin_date<d.date).all():raise ValueError('Forecast origin is not strictly earlier than target.')
    if len(d)>1 and not np.array_equal(d.origin_date.iloc[1:].to_numpy(),d.date.iloc[:-1].to_numpy()):raise ValueError('Forecast origin is not the previous input observation.')
    if not np.allclose(d.close_lag1.iloc[1:],d[TARGET].iloc[:-1],rtol=0,atol=1e-7):raise ValueError('close_lag1 does not equal the preceding close. Check source/split adjustment.')
    if not np.isfinite(d[fs+[TARGET]].to_numpy(float)).all() or (d[TARGET]<=0).any():raise ValueError('Incomplete/nonfinite/invalid feature or target. Do not impute missing text for empirical inference.')
    sp=['history','train','validation','test']
    if not set(d.split).issubset(sp):raise ValueError('Unknown split label.')
    groups={s:np.flatnonzero(d.split.eq(s)) for s in sp}
    if len(groups['history'])<19 or any(len(groups[s])==0 for s in sp[1:]):raise ValueError('Need at least 19 warm-up feature rows and all three splits.')
    if not np.array_equal(np.concatenate(list(groups.values())),np.arange(len(d))):raise ValueError('Split order must be contiguous.')
    if kind=='author_data':
        expected={'train':(1215,'2018-01-02','2022-12-30'),'validation':(242,'2023-01-03','2023-12-29'),'test':(400,'2024-01-02','2025-08-26')}
        for name,(count,start,end) in expected.items():
            dates=d.date.iloc[groups[name]]
            if len(dates)!=count or dates.iloc[0]!=pd.Timestamp(start) or dates.iloc[-1]!=pd.Timestamp(end):
                raise ValueError(f'Original-study {name} requires {count} observations from {start} through {end}; found {len(dates)} from {dates.iloc[0].date()} through {dates.iloc[-1].date()}.')

    for name in [x for x in d if x.endswith('_available_date') or x=='sentiment_observation_date']:
        s=pd.to_datetime(d[name],format='ISO8601');good=s.notna()
        if not (s[good]<=d.origin_date[good]).all():raise ValueError(f'Future feature availability: {name}')
    return d,groups
class Dataset:
    def __init__(self,path,kind,market_only=False):
        self.df,self.splits=validate(pd.read_csv(path),kind,market_only)
        self.kind=kind;self.features=MARKET if market_only else FEATURES
        self.y=self.df[TARGET].to_numpy(float)
        self.dev=np.r_[self.splits['train'],self.splits['validation']]
    def design(self,ix,fs,seq=False):
        ix=np.asarray(ix);a=self.df[fs].to_numpy(float)
        if seq:
            if ix.min()<19:raise ValueError('Sequence has insufficient history.')
            return a[ix[:,None]-np.arange(19,-1,-1)[None,:]]
        return a[ix]
