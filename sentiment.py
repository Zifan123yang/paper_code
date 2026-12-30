"""Lexicon scoring and daily sentiment indicators.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
SENT=['sentiment','directional_volatility','consistency']
def indicators(s):
    """Calendar-day series. Missing days remain missing. Undefined Pearson r -> NaN."""
    s=s.sort_index().asfreq('D')
    v=100*s.diff()/(s.shift().abs()+1e-6)
    c=s.rolling(7,min_periods=7).apply(lambda a: np.corrcoef(a[:-1],a[1:])[0,1] if np.std(a[:-1])>1e-12 and np.std(a[1:])>1e-12 else np.nan,raw=True)
    return pd.DataFrame(dict(sentiment=s,directional_volatility=v,consistency=c))
def score_posts(posts,lexicon,tokenizer='jieba'):
    if tokenizer=='jieba':
        import jieba
        tokenize=lambda s:jieba.lcut(s)
    elif tokenizer=='space':tokenize=lambda s:s.split()
    else:raise ValueError('tokenizer must be jieba or space')
    x=posts.dropna(subset=['platform','post_id','published_at','text']).drop_duplicates(['platform','post_id']).copy()
    x['date']=x.published_at.map(lambda t:pd.Timestamp(t).tz_localize('Asia/Shanghai').normalize().tz_localize(None) if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t).tz_convert('Asia/Shanghai').normalize().tz_localize(None))
    x['text']=x.text.astype(str).str.replace(r'https?://\S+','',regex=True).str.strip()
    x=x[x.text.ne('')]
    def score(text):
        scores=[lexicon[w] for w in tokenize(text) if w in lexicon]
        return float(np.mean(scores)) if scores else 0.
    x['score']=x.text.map(score)
    daily=x.groupby('date').score.agg(['mean','size'])
    a=indicators(daily['mean']);a['n_posts']=daily['size']
    return a
def read_lex(path):
    lex={}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            w,v=line.rsplit(maxsplit=1);lex[w]=float(v)
    return lex
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--posts',type=Path,required=True);p.add_argument('--lexicon',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tokenizer',choices=['jieba','space'],default='jieba');a=p.parse_args()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    score_posts(pd.read_csv(a.posts,dtype={'post_id':str}),read_lex(a.lexicon),a.tokenizer).to_csv(a.out,index_label='date')
