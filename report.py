"""Verified aggregate tables and publication-style figures. No numerical matching."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pandas.plotting import scatter_matrix
from pipeline import scores,METS
from schema import Dataset,SENT
def report(out,data,daily=None):
    out=Path(out);data=Path(data);plan=json.loads((out/'run_plan.json').read_text());kind=plan['kind'];ds=Dataset(data,kind,plan['market_only'])
    test=ds.df.iloc[ds.splits['test']]
    checked=[];preds=[];protocols=[]
    for model,spec in plan['cases']:
        folder=out/f'{model}__{spec}'
        if not (folder/'complete.json').exists():raise ValueError(f'Incomplete: {folder}')
        proto=json.loads((folder/'protocol.json').read_text())
        if proto['data_kind']!=kind or proto['dataset_sha256']!=hashlib.sha256(data.read_bytes()).hexdigest():raise ValueError('Data provenance mismatch.')
        met=pd.read_csv(folder/'per_run_metrics.csv');pred=pd.read_csv(folder/'test_predictions.csv',parse_dates=['date'])
        if set(met.seed)!=set(proto['seeds']) or set(pred.seed)!=set(proto['seeds']):raise ValueError('Missing seed')
        for seed,g in pred.groupby('seed'):
            assert len(g)==len(test) and np.array_equal(g.date.to_numpy(),test.date.to_numpy())
            assert np.allclose(g.actual,test.close_cny_per_gram,atol=1e-7,rtol=0)
            r=met[met.seed==seed].iloc[0]
            for k,v in scores(g.actual,g.predicted).items():
                assert np.isclose(r[k],v,atol=1e-6,rtol=1e-7),(model,spec,seed,k)
        checked.append(pd.read_csv(folder/'summary.csv'));preds.append(pred);protocols.append(proto)
    r=pd.concat(checked,ignore_index=True);p=pd.concat(preds,ignore_index=True);r.to_csv(out/'all_model_results.csv',index=False)
    p.to_csv(out/'all_test_predictions.csv',index=False)
    selected=[]
    for a in protocols:
        selected.extend(dict(data_kind=kind,model=a['model'],spec=a['spec'],feature=f) for f in a['features'])
    pd.DataFrame(selected).to_csv(out/'selected_features.csv',index=False)
    pd.DataFrame([{k:a[k] for k in ['data_kind','model','spec','params','epochs','patience','seeds','search']} for a in protocols]).to_csv(out/'selected_hyperparameters.csv',index=False)
    bench=r[(r.spec=='benchmark') | (r.spec=='rfecv_with') | ((r.spec=='rfecv_without') & plan['market_only'])]
    bench.to_csv(out/'benchmark_results.csv',index=False)
    rr=[]
    for m in ['cnn','dnn']:
        for cname,one,zero in [('sentiment_reported_membership','published_with','published_without'),('sentiment_independent_pipeline','rfecv_with','rfecv_without'),('rfecv','rfecv_with','all_with')]:
            aa=r[(r.model==m)&(r.spec==one)];bb=r[(r.model==m)&(r.spec==zero)]
            if aa.empty or bb.empty:continue
            a,b=aa.iloc[0],bb.iloc[0];row=dict(data_kind=kind,model=m,comparison=cname,n_features_with=a.n_features,n_features_without=b.n_features)
            for k in METS:
                row[k+'_with']=a[k];row[k+'_without']=b[k];row[k+'_change' if k=='R2' else k+'_reduction_pct']=a[k]-b[k] if k=='R2' else 100*(b[k]-a[k])/b[k] if b[k]!=0 else np.nan
            rr.append(row)
    pd.DataFrame(rr).to_csv(out/'ablation_results.csv',index=False)

    if daily is not None:
        s=pd.read_csv(daily,parse_dates=['date']).set_index('date').loc['2018-01-02':'2024-12-31',['sentiment','directional_volatility','consistency']]
        sample='calendar daily sentiment, 2018-2024'
    elif not plan['market_only']:
        ix=ds.df.date.between('2018-01-02','2024-12-31') & ds.df.split.ne('history')
        s=ds.df.loc[ix,['date',*SENT]].set_index('date').rename(columns=dict(zip(SENT,['sentiment','directional_volatility','consistency'])))
        sample='forecast-aligned sentiment, observed rows only (not full calendar)'
    else:s=None;sample='no sentiment; market-only'
    title={'E_data':'Data: E_data','public_proxy':'Independent public-proxy analysis','author_data':'Author-provided research data'}[kind]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    if s is not None:
        s.agg(['count','mean','std','min','median','max','skew','kurt']).rename_axis('statistic').to_csv(out/'sentiment_descriptive.csv')
        s.corr().to_csv(out/'sentiment_correlation.csv');(out/'sentiment_summary_scope.txt').write_text(title+'\n'+sample+'\n')
        tr_end=ds.df.date.iloc[ds.splits['train'][-1]]
        tr_start=ds.df.date.iloc[ds.splits['train'][0]]
        st=s.loc[tr_start:tr_end,'sentiment'];ilr=[]
        for length in [3,5,7,10,14]:
            z=pd.concat([st.rename('raw'),st.rolling(length,min_periods=length).mean().rename('smooth')],axis=1).dropna()
            base=z.raw.var();ilr.append(dict(data_kind=kind,window=length,common_n=len(z),ILR=(base-z.smooth.var())/base if base>0 else np.nan,convention='trailing rolling mean; common aligned training observations'))
        pd.DataFrame(ilr).to_csv(out/'information_loss_diagnostic.csv',index=False)
        mu,sd=st.mean(),st.std();ext=s[['sentiment']].copy();ext['training_mean']=mu;ext['training_sd']=sd;ext['extreme_flag']=(ext.sentiment-mu).abs()>2*sd
        ext.to_csv(out/'extreme_sentiment_flags.csv',index_label='date')
        fig,ax=plt.subplots(3,1,figsize=(10.5,7.5),sharex=True)
        for a,c in zip(ax,s):a.plot(s.index,s[c],lw=.75,color='#0f766e');a.set_ylabel(c.replace('_',' '));a.grid(alpha=.15)
        fig.suptitle(title+'\nSentiment series',fontsize=13);fig.tight_layout();fig.savefig(out/'sentiment_series.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(1,3,figsize=(11,3.5))
        for a,c in zip(ax,s):a.hist(s[c].dropna(),bins=30,color='#0f766e',alpha=.85);a.set_title(c.replace('_',' '))
        fig.suptitle(title,fontsize=11);fig.tight_layout();fig.savefig(out/'sentiment_distributions.png',dpi=150);plt.close(fig)
        axes=scatter_matrix(s.dropna(),figsize=(8,8),diagonal='hist',alpha=.25,color='#0f766e',hist_kwds={'bins':25});fig=axes[0,0].figure;fig.suptitle(title,fontsize=11);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(out/'sentiment_scatter_matrix.png',dpi=140);plt.close(fig)
        fig,ax=plt.subplots(figsize=(5,4));cor=s.corr();im=ax.imshow(cor,vmin=-1,vmax=1,cmap='RdBu_r')
        ax.set_xticks(range(3),labels=['Intensity','Volatility','Consistency'],rotation=25);ax.set_yticks(range(3),labels=['Intensity','Volatility','Consistency'])
        for i in range(3):
            for j in range(3):ax.text(j,i,f'{cor.iloc[i,j]:.2f}',ha='center',va='center')
        fig.colorbar(im,ax=ax,shrink=.6);fig.suptitle(title,fontsize=10);fig.tight_layout();fig.savefig(out/'sentiment_correlation.png',dpi=150);plt.close(fig)
    if len(p):
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
        for ax,m in zip(axes,['cnn','dnn']):
            ax.plot(test.date,test.close_cny_per_gram,color='black',lw=1.4,label='Actual in dataset')
            for spec,color in [('published_without','#b45309'),('published_with','#0f766e')]:
                a=p[(p.model==m)&(p.spec==spec)&(p.seed==42)]
                if len(a):ax.plot(a.date,a.predicted,lw=1.1,label=spec.replace('_',' '),color=color)
            ax.set_title(m.upper()+' — representative seed 42');ax.legend(loc='upper left',fontsize=8);ax.set_ylabel('Price');ax.grid(alpha=.15)
        fig.suptitle(title,fontsize=11);fig.tight_layout();fig.savefig(out/'prediction_trajectories.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    if len(bench):ax.bar(bench.model,bench.RMSE,color='#0f766e');ax.set_ylabel('RMSE');ax.tick_params(axis='x',rotation=25)
    ax.set_title(title);fig.tight_layout();fig.savefig(out/'benchmark_rmse.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,m in zip(axes,['cnn','dnn']):
        for spec in ['rfecv_with','rfecv_without']:
            f=out/f'{m}__{spec}'/'rfecv_curve.csv'
            if f.exists():
                z=pd.read_csv(f);ax.plot(z.k,z.validation_mse,marker='o',ms=2,label=spec)
        ax.set_title(m.upper());ax.set_xlabel('Retained variables');ax.set_ylabel('Pre-test CV MSE')
        if ax.lines:ax.legend(fontsize=8)
    fig.suptitle(title,fontsize=11);fig.tight_layout();fig.savefig(out/'rfecv_curves.png',dpi=150);plt.close(fig)
    (out/'verification.json').write_text(json.dumps(dict(data_kind=kind,notice=title,verified=True,n_cases=len(plan['cases']),n_test=len(test),n_forecast_rows=len(p),data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),metric_recomputed=True),indent=2))
    print(bench[['model','spec','runs','n_features']+METS].to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--daily-sentiment',type=Path);a=p.parse_args();report(a.out,a.data,a.daily_sentiment)
