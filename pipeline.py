"""Training, validation-only hyperparameter selection, expanding fold RFECV.
Actual target values remain on the untransformed CNY/gram scale in metrics.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,itertools,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from schema import Dataset,MARKET,SENT,FEATURES,PUBLISHED,SEEDS,KINDS
from networks import train_network
NEURAL={'cnn','dnn','lstm','gru'}
SEQ={'cnn','lstm','gru'}
MODELS=['persistence','svr','random_forest','xgboost','lstm','gru','cnn','dnn']
METS=['MAE','RMSE','R2','MAPE_percent']
BASE={
 'svr':dict(C=10,gamma=.01,epsilon=.05),
 'random_forest':dict(n_estimators=500,max_depth=10,min_samples_leaf=2,max_features='sqrt'),
 'xgboost':dict(n_estimators=400,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,reg_lambda=5),
 'cnn':dict(filters=64,kernel=3,dropout=.2,lr=.001,batch=32),
 'dnn':dict(hidden=(128,64,32),dropout=.2,lr=.001,batch=32,decay=.0001),
 'lstm':dict(units=64,layers=1,dropout=.2,lr=.001,batch=32),
 'gru':dict(units=64,layers=1,dropout=.2,lr=.0005,batch=32)}
SPACES={
 'svr':dict(C=[1,10,100],gamma=['scale',.01,.1],epsilon=[.01,.05,.1]),
 'random_forest':dict(n_estimators=[200,500,800],max_depth=[6,10,None],min_samples_leaf=[1,2,4],max_features=['sqrt',.5,1.]),
 'xgboost':dict(n_estimators=[200,400,600],max_depth=[3,5,7],learning_rate=[.01,.05,.1],subsample=[.8,1.],colsample_bytree=[.8,1.],reg_lambda=[1,5,10]),
 'cnn':dict(filters=[32,64,128],kernel=[2,3,5],dropout=[.1,.2,.3],lr=[.0001,.0005,.001],batch=[16,32,64]),
 'dnn':dict(hidden=[(128,64),(128,64,32),(256,128,64)],dropout=[.1,.2,.3],lr=[.0001,.0005,.001],decay=[0,.0001,.001],batch=[16,32,64]),
 'lstm':dict(units=[32,64,128],layers=[1,2],dropout=[.1,.2,.3],lr=[.0001,.0005,.001],batch=[16,32,64]),
 'gru':dict(units=[32,64,128],layers=[1,2],dropout=[.1,.2,.3],lr=[.0001,.0005,.001],batch=[16,32,64])}
def candidates(model,search):
    base=BASE[model]
    if search=='fixed':return [base]
    if search=='factor':return [base]+[dict(base,**{k:v}) for k,vs in SPACES[model].items() for v in vs if v!=base[k]]
    if search=='grid':return [dict(zip(SPACES[model],v)) for v in itertools.product(*SPACES[model].values())]
    raise ValueError(search)
def scores(y,p):
    y,p=np.array(y,float),np.array(p,float)
    if len(y)!=len(p) or not np.isfinite(y).all() or not np.isfinite(p).all() or (y==0).any():raise ValueError('Invalid predictions/targets')
    d=y-p;return dict(MAE=float(abs(d).mean()),RMSE=float(np.sqrt(np.mean(d*d))),R2=float(r2_score(y,p)),MAPE_percent=float(100*np.mean(np.abs(d/y))))
def fit(ds,m,fs,tr,pr,hp,seed,epochs,patience,stop=False):
    if m=='persistence':return ds.df.close_lag1.to_numpy(float)[pr],0
    if np.max(tr)>=np.min(pr):raise ValueError('Fit must precede evaluation')
    if stop and np.intersect1d(pr,ds.splits['test']).size:raise ValueError('Test labels cannot select stopping epoch.')

    sc=ds.splits['train'] if np.array_equal(tr,ds.dev) else tr
    sx=StandardScaler().fit(ds.design(sc,fs));sy=StandardScaler().fit(ds.y[sc,None])
    def X(ix):
        a=ds.design(ix,fs,m in SEQ);return sx.transform(a.reshape(-1,len(fs))).reshape(a.shape)
    y=sy.transform(ds.y[tr,None]).ravel();xt,xp=X(tr),X(pr)
    if m in NEURAL:
        vy=sy.transform(ds.y[pr,None]).ravel() if stop else None
        pred,e=train_network(m,hp,xt,y,xp,seed,epochs=epochs,patience=patience,vy=vy)
    else:
        if m=='svr':obj=SVR(kernel='rbf',**hp)
        elif m=='random_forest':obj=RandomForestRegressor(**hp,random_state=seed,n_jobs=1)
        elif m=='xgboost':
            from xgboost import XGBRegressor
            obj=XGBRegressor(**hp,random_state=seed,n_jobs=1,tree_method='hist',objective='reg:squarederror')
        else:raise ValueError(m)
        obj.fit(xt,y);pred,e=obj.predict(xp),0
    return sy.inverse_transform(np.asarray(pred).reshape(-1,1)).ravel(),e
def ranking(ds,ix,fs):
    x=StandardScaler().fit_transform(ds.design(ix,fs));y=StandardScaler().fit_transform(ds.y[ix,None]).ravel()
    active=list(range(len(fs)));path={len(active):list(fs)}
    while len(active)>1:
        reg=SVR(kernel='linear',C=1,epsilon=.1).fit(x[:,active],y)
        active.pop(int(np.argmin(reg.coef_.ravel()**2)));path[len(active)]=[fs[i] for i in active]
    return path
def rfecv(ds,m,eligible,epochs,patience,out):
    rr=[]
    for fold,(a,b) in enumerate(TimeSeriesSplit(n_splits=5).split(ds.dev),1):
        tr,va=ds.dev[a],ds.dev[b];path=ranking(ds,tr,eligible)
        for k,fs in sorted(path.items()):
            pred,e=fit(ds,m,fs,tr,va,BASE[m],42,epochs,patience,False)
            rr.append(dict(fold=fold,k=k,validation_mse=float(np.mean((ds.y[va]-pred)**2)),features=';'.join(fs),epochs=e,train_end=str(ds.df.date.iloc[tr[-1]].date()),validation_start=str(ds.df.date.iloc[va[0]].date()),validation_end=str(ds.df.date.iloc[va[-1]].date())))
        pd.DataFrame(rr).to_csv(out/'rfecv_folds.csv',index=False)
        print(f'{m} RFECV fold {fold}/5',flush=True)
    curve=pd.DataFrame(rr).groupby('k',as_index=False).validation_mse.mean().sort_values('k')
    curve.to_csv(out/'rfecv_curve.csv',index=False)
    k=int(curve.sort_values(['validation_mse','k']).iloc[0].k)
    return ranking(ds,ds.dev,eligible)[k],ranking(ds,ds.splits['train'],eligible)[k]
def tune(ds,m,features,out,search,epochs,patience,tune_seeds):
    rows=[];cc=candidates(m,search);tr,va=ds.splits['train'],ds.splits['validation']
    for i,hp in enumerate(cc):
        for seed in SEEDS[:tune_seeds if m in NEURAL or m in ('random_forest','xgboost') else 1]:
            p,e=fit(ds,m,features,tr,va,hp,seed,epochs,patience,m in NEURAL)
            rows.append(dict(candidate=i,seed=seed,validation_mse=float(np.mean((ds.y[va]-p)**2)),epoch=e,params=json.dumps(hp)))
        pd.DataFrame(rows).to_csv(out/'tuning.csv',index=False)
    best=int(pd.DataFrame(rows).groupby('candidate').validation_mse.mean().idxmin())
    return cc[best]
def aggregate(rr):
    frame=pd.DataFrame(rr);r={}
    for k in METS:
        r[k]=float(frame[k].mean())
        if k!='R2':r[k+'_sd']=float(frame[k].std(ddof=1)) if len(frame)>1 else np.nan
    return r
def run_case(path,kind,model,spec,out,profile,search,epochs,patience,rf_epochs,nseeds,tune_seeds,market_only=False):
    start=time.monotonic();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError(f'Use an empty directory: {out}')
    ds=Dataset(path,kind,market_only)
    tr,va,te=[ds.splits[k] for k in ['train','validation','test']]
    if model=='persistence':eligible=['close_lag1']
    elif spec.startswith('published'):eligible=list(PUBLISHED[model]);eligible+=SENT if spec.endswith('_with') else []
    elif spec.endswith('_without') or market_only:eligible=MARKET
    else:eligible=FEATURES
    if market_only and set(eligible)-set(MARKET):raise ValueError('Market-only data cannot use sentiment.')
    if spec.startswith('rfecv'):fs,tfs=rfecv(ds,model,eligible,rf_epochs,patience,out)
    else:fs=tfs=eligible
    hp=tune(ds,model,tfs,out,search,epochs,patience,tune_seeds) if model!='persistence' else {}
    num=1 if model in ('persistence','svr') else min(5,nseeds) if model in ('random_forest','xgboost') else nseeds
    meta=dict(data_kind=kind,model=model,spec=spec,profile=profile,search=search,params=hp,features=fs,tuning_features=tfs,rf_epochs=rf_epochs,epochs=epochs,patience=patience,seeds=SEEDS[:num],tune_seeds=tune_seeds,split_counts={k:len(i) for k,i in ds.splits.items()},dataset_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),feature_selection='linear SVR recursive elimination + downstream architecture validation; five expanding folds' if spec.startswith('rfecv') else 'fixed candidates')
    (out/'protocol.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    rr=[];pp=[]
    for seed in SEEDS[:num]:
        if model in NEURAL:_,e=fit(ds,model,tfs,tr,va,hp,seed,epochs,patience,True)
        else:e=0
        p,_=fit(ds,model,fs,ds.dev,te,hp,seed,e or epochs,patience,False)
        rr.append(dict(data_kind=kind,model=model,spec=spec,seed=seed,n_features=len(fs),epoch=e,**scores(ds.y[te],p)))
        pp.extend(dict(data_kind=kind,model=model,spec=spec,seed=seed,date=str(ds.df.date.iloc[j].date()),actual=float(ds.y[j]),predicted=float(v)) for j,v in zip(te,p))
        pd.DataFrame(rr).to_csv(out/'per_run_metrics.csv',index=False);pd.DataFrame(pp).to_csv(out/'test_predictions.csv',index=False)
        pd.DataFrame([dict(data_kind=kind,model=model,spec=spec,runs=len(rr),n_features=len(fs),**aggregate(rr))]).to_csv(out/'summary.csv',index=False)
        print(f'{kind} {model} {spec}: seed {seed} MAE={rr[-1]["MAE"]:.3f} RMSE={rr[-1]["RMSE"]:.3f}',flush=True)
    (out/'complete.json').write_text(json.dumps({'complete':True,'duration_seconds':time.monotonic()-start,'runs':num},indent=2))
    return str(out)
