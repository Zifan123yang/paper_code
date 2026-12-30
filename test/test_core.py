import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import unittest,tempfile
from unittest.mock import patch
from pathlib import Path
import numpy as np,pandas as pd
from schema import Dataset,validate,FEATURES,SENT,KINDS
from sentiment import indicators,score_posts
from pipeline import fit,scores,candidates,ranking,BASE
from networks import Recurrent,train_network
def fixture():
    n=19+100+25+20
    dates=pd.bdate_range('2020-01-01',periods=n+1)
    rng=np.random.default_rng(22)
    y=200+np.cumsum(rng.normal(size=n))
    df=pd.DataFrame(rng.normal(size=(n,len(FEATURES))),columns=FEATURES)
    df['close_cny_per_gram']=y;df['close_lag1']=np.r_[200.,y[:-1]]
    df['date']=dates[1:];df['origin_date']=dates[:-1]
    df['split']=['history']*19+['train']*100+['validation']*25+['test']*20
    df['data_kind']='test_fixture'
    return df
class TestCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'fixture.csv';fixture().to_csv(p,index=False)
            with patch('schema.KINDS',KINDS|{'test_fixture'}):cls.ds=Dataset(p,'test_fixture')
    def test_split_counts(self):
        self.assertEqual({k:len(v) for k,v in self.ds.splits.items()},{'history':19,'train':100,'validation':25,'test':20})
        self.assertEqual(len(FEATURES),24)
    def test_bundled_data(self):
        p=Path(__file__).resolve().parents[1]/'data'/'data.csv'
        ds=Dataset(p,'E_data')
        self.assertEqual({k:len(v) for k,v in ds.splits.items()},{'history':19,'train':1215,'validation':242,'test':400})
        with self.assertRaises(ValueError):Dataset(p,'author_data')
        with self.assertRaises(ValueError):Dataset(p,'public_proxy')
    def test_kind_guard(self):
        with self.assertRaises(ValueError):validate(fixture(),'public_proxy')
    def test_origin_guard(self):
        df=self.ds.df.copy();df.loc[99,'origin_date']=df.loc[99,'date']
        with patch('schema.KINDS',KINDS|{'test_fixture'}),self.assertRaises(ValueError):validate(df,'test_fixture')
    def test_original_split_guard(self):
        df=fixture();df['data_kind']='author_data'
        with self.assertRaisesRegex(ValueError,'Original-study'):validate(df,'author_data')
    def test_row_provenance_guard(self):
        df=fixture();df['data_kind']='public_proxy';df['sentiment_data_kind']='unverified'
        with self.assertRaisesRegex(ValueError,'row-level provenance'):validate(df,'public_proxy')
    def test_persistence_exact(self):
        te=self.ds.splits['test'];p,_=fit(self.ds,'persistence',['close_lag1'],self.ds.dev,te,{},42,1,1)
        np.testing.assert_allclose(p,self.ds.y[te-1],rtol=0,atol=1e-7)
    def test_metric_math(self):
        q=scores([100,200],[90,220]);self.assertAlmostEqual(q['MAE'],15);self.assertAlmostEqual(q['RMSE'],np.sqrt(250));self.assertAlmostEqual(q['MAPE_percent'],10)
    def test_no_test_early_stop(self):
        with self.assertRaises(ValueError):fit(self.ds,'dnn',['close_lag1'],self.ds.dev,self.ds.splits['test'],BASE['dnn'],42,1,1,True)
    def test_sequence(self):
        k=self.ds.splits['train'][:3];a=self.ds.design(k,FEATURES,True)
        self.assertEqual(a.shape,(3,20,24));np.testing.assert_array_equal(a[0,-1],self.ds.design(k,FEATURES)[0]);np.testing.assert_array_equal(a[0,0],self.ds.design(np.array([k[0]-19]),FEATURES)[0])
    def test_sentiment(self):
        s=pd.Series([.2,.4,.3,.5,.2,.4,.3],index=pd.date_range('2020-01-01',periods=7));a=indicators(s)
        self.assertAlmostEqual(a.directional_volatility.iloc[1],100*.2/(.2+1e-6))
        self.assertAlmostEqual(a.consistency.iloc[-1],np.corrcoef(s.iloc[:-1],s.iloc[1:])[0,1])
        self.assertTrue(pd.isna(a.consistency.iloc[5]))
    def test_dedup_text(self):
        a=pd.DataFrame([['x','1','2020-01-01','好 坏'],['x','1','2020-01-01','好 坏'],['x','2','2020-01-01','好 好']],columns=['platform','post_id','published_at','text'])
        s=score_posts(a,{'好':1.,'坏':-1.},'space')
        self.assertEqual(s.n_posts.iloc[0],2);self.assertAlmostEqual(s.sentiment.iloc[0],.5)
    def test_rank_nested(self):
        fs=FEATURES[:5];ix=self.ds.splits['train'][:80]
        path=ranking(self.ds,ix,fs)
        self.assertEqual(set(path),set(range(1,6)))
        for k in range(1,5):self.assertTrue(set(path[k]).issubset(path[k+1]))
    def test_recurrent_and_stacked(self):
        rng=np.random.default_rng(1);x=rng.normal(size=(12,20,3));y=rng.normal(size=12)
        for m in ['cnn','dnn','lstm','gru']:
            for layers in ([1,2] if m in ['lstm','gru'] else [1]):
                hp=dict(BASE[m],batch=6)
                if m in ['lstm','gru']:hp.update(units=4,layers=layers)
                if m=='cnn':hp.update(filters=4)
                if m=='dnn':hp.update(hidden=(8,4))
                xx=x[:,-1,:] if m=='dnn' else x
                p,e=train_network(m,hp,xx,y,xx,42,epochs=2,patience=2)
                self.assertTrue(np.isfinite(p).all());self.assertEqual(len(p),12);self.assertEqual(e,2)
    def test_recurrent_input_gradient(self):
        for m in ['lstm','gru']:
            rng=np.random.default_rng(4);layer=Recurrent(2,3,m,rng,return_sequences=True)
            x=rng.normal(size=(2,3,2)).astype(np.float32);g=rng.normal(size=(2,3,3)).astype(np.float32)
            layer.forward(x,True);dx=layer.backward(g)
            j=(1,1,0);step=1e-3;xx=x.copy();xx[j]+=step;plus=(layer.forward(xx,False)*g).sum();xx[j]-=2*step;minus=(layer.forward(xx,False)*g).sum()
            self.assertAlmostEqual(float(dx[j]),float((plus-minus)/(2*step)),delta=.005)
    def test_full_grid(self):
        self.assertEqual(len(candidates('cnn','grid')),243)
        self.assertEqual(len(candidates('dnn','grid')),243)
        self.assertTrue(any(p['layers']==2 for p in candidates('gru','grid')))
    def test_all_models_smoke(self):
        tr=self.ds.splits['train'][:60];va=self.ds.splits['train'][60:70]
        for m in ['svr','random_forest','xgboost','lstm','gru','cnn','dnn']:
            hp=dict(BASE[m])
            if m in ['random_forest','xgboost']:hp['n_estimators']=3
            p,_=fit(self.ds,m,FEATURES[:3],tr,va,hp,42,1,1,False)
            self.assertEqual(len(p),10);self.assertTrue(np.isfinite(p).all())
if __name__=='__main__':unittest.main()
