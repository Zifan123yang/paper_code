import argparse
from pathlib import Path
import numpy as np
import pandas as pd

METRICS=['MAE','RMSE','R2','MAPE_percent']
def compare(results, out):
    ref=pd.read_csv(Path(__file__).parent/'data'/'paper_reported_metrics.csv')
    actual=pd.read_csv(results)
    if actual.duplicated(['model','spec']).any():
        raise ValueError('Expected one summary row per model and specification.')
    if not {'model','spec','data_kind',*METRICS}.issubset(actual):
        raise ValueError('Use all_model_results.csv from a completed run.')
    if not set(actual.data_kind).issubset({'author_data','public_proxy'}):
        raise ValueError('Paper comparison requires observed research data.')
    x=actual.merge(ref,on=['model','spec'],suffixes=('_computed','_reported'),validate='one_to_one')
    for m in METRICS:
        x[m+'_difference']=x[m+'_computed']-x[m+'_reported']
        x[m+'_matches_reported_precision']=np.isclose(x[m+'_difference'],0,atol=.005,rtol=0)
    x['all_match_reported_precision']=x[[m+'_matches_reported_precision' for m in METRICS]].all(axis=1)
    Path(out).parent.mkdir(parents=True,exist_ok=True)
    x.to_csv(out,index=False)
    print(x[['data_kind','model','spec','all_match_reported_precision']].to_string(index=False))
    return x

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    compare(a.results,a.out)
