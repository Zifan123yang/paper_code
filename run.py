"""Gold futures forecasting on authorized research inputs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from pipeline import run_case,MODELS
from schema import Dataset,KINDS
ROOT=Path(__file__).resolve().parent
PROFILES={'paper':dict(epochs=200,patience=20,rf_epochs=30,nseeds=10,tune_seeds=3,search='grid'),
          'smoke':dict(epochs=2,patience=2,rf_epochs=1,nseeds=1,tune_seeds=1,search='fixed')}
def plan(market_only,models):
    cases=[]

    for m in ('cnn','dnn'):
        if m in models:
            cases += [(m,s) for s in (['rfecv_without','all_without','published_without'] if market_only else ['rfecv_with','rfecv_without','all_with','published_with','published_without'])]
    for m in MODELS:
        if m not in ('cnn','dnn') and m in models:cases.append((m,'benchmark'))
    return cases
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'data'/'data.csv')
    p.add_argument('--data-kind',choices=sorted(KINDS),default='E_data');p.add_argument('--out',type=Path,default=ROOT/'runs'/'check');p.add_argument('--daily-sentiment',type=Path)
    p.add_argument('--profile',choices=PROFILES,default='smoke');p.add_argument('--search',choices=['fixed','factor','grid'])
    p.add_argument('--jobs',type=int,default=2);p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS);p.add_argument('--market-only',action='store_true')
    for k in ['epochs','patience','rf_epochs','nseeds','tune_seeds']:p.add_argument('--'+k.replace('_','-'),type=int)
    a=p.parse_args()
    cfg=dict(PROFILES[a.profile])
    for k in cfg:
        if getattr(a,k,None) is not None:cfg[k]=getattr(a,k)
    if not (1<=cfg['nseeds']<=10 and 1<=cfg['tune_seeds']<=10 and cfg['epochs']>0 and cfg['rf_epochs']>0 and cfg['patience']>0 and a.jobs>=1):p.error('Invalid run budget.')

    if 'xgboost' in a.models:
        try:import xgboost
        except ImportError:raise SystemExit('Install XGBoost via requirements.txt (not substituted).')
    Dataset(a.data,a.data_kind,a.market_only)
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):raise SystemExit('Choose a new empty --out.')
    cases=plan(a.market_only,a.models)
    (a.out/'run_plan.json').write_text(json.dumps(dict(kind=a.data_kind,profile=a.profile,data=str(a.data.resolve()),cases=cases,market_only=a.market_only,settings=cfg),indent=2))
    tasks=[(a.data.resolve(),a.data_kind,m,s,a.out.resolve()/f'{m}__{s}',a.profile,cfg['search'],cfg['epochs'],cfg['patience'],cfg['rf_epochs'],cfg['nseeds'],cfg['tune_seeds'],a.market_only) for m,s in cases]
    if a.jobs==1:
        for task in tasks:run_case(*task)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            fut={pool.submit(run_case,*task):task[2:4] for task in tasks}
            for f in as_completed(fut):print('COMPLETE',f.result(),flush=True)
    from report import report
    report(a.out,a.data,a.daily_sentiment)
if __name__=='__main__':main()
