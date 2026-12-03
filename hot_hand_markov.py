"""Markov calculations: three-shot trip distribution, held-out transition forecasts."""
from pathlib import Path
from itertools import product
import pandas as pd, numpy as np, json
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'hot_hand_work'
f=pd.read_csv(OUT/'clean_free_throws.csv.gz'); t=f[f['size']==3].pivot(index='trip',columns='pos',values='made').to_numpy(); p=t.mean(axis=0)
T=[]
for i in (0,1):
    a=t[t[:,i]==1,i+1].mean(); b=t[t[:,i]==0,i+1].mean(); T.append(np.array([[a,1-a],[b,1-b]]))
probs=[]
for s in product((0,1),repeat=3):
    v=np.array(s); q0=float(np.prod(np.where(v,p,1-p))); q1=float((p[0] if s[0] else 1-p[0])*T[0][1-s[0],1-s[1]]*T[1][1-s[1],1-s[2]]); act=float(np.mean(np.all(t==v,axis=1))); probs.append(dict(sequence=''.join('M' if x else 'F' for x in s),makes=sum(s),observed=act,independent=q0,markov=q1))
# Fit count-based player-specific matrices on first two seasons; use player/context/position smoothing.
f['prev']=f.made.shift(); f['same']=f.runid.eq(f.runid.shift()); f['context']=np.where(f.trip.eq(f.trip.shift()),'within','between'); d=f[f.same].copy(); tr=d[d.season<2024].copy(); te=d[d.season==2024].copy(); keys=['PLAYER1_ID','context','size','pos']; context=keys[1:]; pool=tr.groupby(context).made.agg(['sum','count']).rename(columns={'sum':'pool_s','count':'pool_n'}); train=tr.groupby(keys).made.agg(['sum','count']).rename(columns={'sum':'s','count':'n'}); hist=tr.groupby(keys+['prev']).made.agg(['sum','count']).rename(columns={'sum':'hs','count':'hn'}); te=te.join(pool,on=context).join(train,on=keys).join(hist,on=keys+['prev']); te[['s','n','hs','hn']]=te[['s','n','hs','hn']].fillna(0); prior=(te.pool_s/te.pool_n).fillna(tr.made.mean()); base=(te.s+20*prior)/(te.n+20); dependent=(te.hs+20*base)/(te.hn+20)
def metrics(p):
    y=te.made.to_numpy(); p=np.clip(np.asarray(p),1e-8,1-1e-8); return dict(n=len(y),brier=float(np.mean((y-p)**2)),log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))))
res=dict(triple_count=len(t),first_probs=p.tolist(),matrices=[x.tolist() for x in T],sequences=probs,prediction={'independent':metrics(base),'markov':metrics(dependent)})
(OUT/'markov_results.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
