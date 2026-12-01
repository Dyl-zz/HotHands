"""Individual two-shot-trip tests; run after hot_hand_analysis.py."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import hypergeom
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'hot_hand_work'
f=pd.read_csv(OUT/'clean_free_throws.csv.gz'); a=f[(f['size']==2)&(f.pos==1)].set_index('trip'); b=f[(f['size']==2)&(f.pos==2)].set_index('trip'); p=a[['season','GAME_ID','PLAYER1_ID','PLAYER1_NAME','made']].rename(columns={'made':'first'}).join(b.made.rename('second')).reset_index(); rng=np.random.default_rng(242); R=19999
rows=[]
for pid,g in p.groupby('PLAYER1_ID'):
   n=len(g); m=int(g['first'].sum()); k=int(g.second.sum()); h=int((g['first']*g.second).sum())
   if n<200 or min(m,n-m)<40: continue
   raw=h/m-(k-h)/(n-m); row=dict(player=g.PLAYER1_NAME.mode().iloc[0],pairs=n,first_make=m,first_miss=n-m,after_make=h/m,after_miss=(k-h)/(n-m),raw=raw)
   for name,keys in [('season',['season']),('game',['GAME_ID'])]:
       tab=g.groupby(keys).agg(n=('first','size'),m=('first','sum'),k=('second','sum'))
       nn=tab.n.to_numpy(); mm=tab.m.to_numpy(); kk=tab.k.to_numpy(); expected=(mm*kk/nn).sum(); null=expected/m-(k-expected)/(n-m)
       # In each block the number of made second shots among made first shots is hypergeometric.
       # Fixed cases add their deterministic value; others sampled in vectorized batches.
       lo=np.maximum(0,mm+kk-nn); hi=np.minimum(mm,kk); vary=lo!=hi; sim=np.full(R,lo[~vary].sum(),dtype=int)
       if vary.any(): sim+=rng.hypergeometric(kk[vary],nn[vary]-kk[vary],mm[vary],size=(R,int(vary.sum()))).sum(axis=1)
       pval=min(1,2*min((1+(sim>=h).sum())/(R+1),(1+(sim<=h).sum())/(R+1)))
       row.update({name+'_null':null,name+'_adjusted':raw-null,name+'_p':pval})
   rows.append(row)
d=pd.DataFrame(rows)
for name in ['season','game']:
   z=d[name+'_p'].to_numpy(); order=np.argsort(z); q=np.minimum.accumulate((z[order]*len(z)/np.arange(1,len(z)+1))[::-1])[::-1]; d.loc[order,name+'_q']=np.minimum(1,q)
d.to_csv(OUT/'player_results.csv',index=False); print(len(d)); print(d.sort_values('season_adjusted').iloc[np.r_[0:10,-10:0]].to_string(index=False));print('both stable'); print(d.sort_values('game_adjusted').iloc[np.r_[0:5,-5:0]].to_string(index=False))

