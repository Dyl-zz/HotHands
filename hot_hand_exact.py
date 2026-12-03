"""Exact conditional two-shot test via convolution; pooled multiplicity adjustment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from scipy.signal import fftconvolve
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'hot_hand_work'
f=pd.read_csv(OUT/'clean_free_throws.csv.gz')
a=f[(f['size']==2)&(f.pos==1)].set_index('trip')
b=f[(f['size']==2)&(f.pos==2)].set_index('trip')
p=a[['season','GAME_ID','PLAYER1_ID','made']].rename(columns={'made':'first'}).join(b.made.rename('second'))
n=len(p); m=int(p['first'].sum()); k=int(p.second.sum()); h=int((p['first']*p.second).sum()); raw=h/m-(k-h)/(n-m)
results={}
for name,keys in [('season',['season','PLAYER1_ID']),('game',['GAME_ID','PLAYER1_ID'])]:
    tab=p.groupby(keys).agg(n=('first','size'),m=('first','sum'),k=('second','sum'))
    offset=0; pmfs=[]
    for nn,mm,kk in tab.itertuples(index=False,name=None):
        lo=max(0,mm+kk-nn); hi=min(mm,kk); offset+=lo
        if hi>lo:
            v=hypergeom.pmf(np.arange(lo,hi+1),nn,mm,kk); pmfs.append(v/v.sum())
    # Balanced pairwise convolution keeps the computation efficient.
    while len(pmfs)>1:
        new=[]
        for i in range(0,len(pmfs)-1,2):
            v=fftconvolve(pmfs[i],pmfs[i+1]); v=np.maximum(v,0); new.append(v/v.sum())
        if len(pmfs)%2: new.append(pmfs[-1])
        pmfs=new
    v=pmfs[0] if pmfs else np.ones(1); j=h-offset
    lower=v[:j+1].sum(); upper=v[j:].sum(); expected=(tab.m*tab.k/tab.n).sum(); null=expected/m-(k-expected)/(n-m)
    results[name]=dict(n=n,m=m,k=k,h=h,expected_h=float(expected),raw=raw,null=float(null),adjusted=float(raw-null),p=float(min(1,2*min(lower,upper))))
r=pd.read_csv(OUT/'results.csv'); labels=[]; ps=[]
for name in ['season','game']:
    for i,row in r.iterrows():
        labels.append((name,row.context)); ps.append(results[name]['p'] if i==0 else row[name+'_p_two'])
pv=np.array(ps); order=np.argsort(pv); q=np.empty(len(pv)); q[order]=np.minimum(1,np.minimum.accumulate((pv[order]*len(pv)/np.arange(1,len(pv)+1))[::-1])[::-1]); multi=pd.DataFrame(labels,columns=['null','context']); multi['p']=pv; multi['BH_q']=q; multi['Bonferroni_p']=np.minimum(1,pv*len(pv)); multi.to_csv(OUT/'pooled_multiple_testing.csv',index=False)
(OUT/'exact_results.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2));print(multi.sort_values('p').head(7).to_string(index=False))
