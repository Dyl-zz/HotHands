"""Reproduce analysis: python hot_hand_analysis.py (with original archives beside script).
Dependencies: pandas, numpy, scikit-learn. Outputs in hot_hand_work/.
"""
from pathlib import Path
import tarfile, numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import log_loss, brier_score_loss
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'hot_hand_work'; OUT.mkdir(exist_ok=True)
COLS='GAME_ID EVENTNUM EVENTMSGTYPE EVENTMSGACTIONTYPE PERIOD PCTIMESTRING HOMEDESCRIPTION NEUTRALDESCRIPTION VISITORDESCRIPTION PLAYER1_ID PLAYER1_NAME'.split()
parts=[]; audit=[]
for year in (2022,2023,2024):
    with tarfile.open(ROOT/f'nbastats_{year}.tar.xz') as t: d=pd.read_csv(t.extractfile(t.getmembers()[0]),usecols=COLS,low_memory=False)
    d=d[d.GAME_ID.astype(str).str.startswith('2'+str(year)[-2:])]; games=d.GAME_ID.nunique()
    d=d[d.EVENTMSGTYPE.isin([3,7])].copy(); d['desc']=d[['HOMEDESCRIPTION','NEUTRALDESCRIPTION','VISITORDESCRIPTION']].fillna('').agg(' '.join,axis=1).str.strip()
    bad=d[(d.EVENTMSGTYPE==7)&d.desc.str.contains(r'lane|free throw',case=False,regex=True)][['GAME_ID','PERIOD','PCTIMESTRING']].drop_duplicates().assign(bad=True)
    f=d[d.EVENTMSGTYPE==3].copy(); raw=len(f); f=f.merge(bad,how='left',on=['GAME_ID','PERIOD','PCTIMESTRING']); f['bad']=f.bad.eq(True)
    f=f.sort_values(['GAME_ID','PLAYER1_ID','EVENTNUM'],kind='stable').reset_index(drop=True); f['season']=year; f['made']=(~f.desc.str.startswith('MISS')).astype(int)
    pos={10:(1,1),11:(1,2),12:(2,2),13:(1,3),14:(2,3),15:(3,3)}
    f['pos']=f.EVENTMSGACTIONTYPE.map({k:v[0] for k,v in pos.items()}).fillna(0).astype(int); f['size']=f.EVENTMSGACTIONTYPE.map({k:v[1] for k,v in pos.items()}).fillna(0).astype(int)
    f['validrow']=(f.pos>0)&~f.bad&f.desc.str.contains(r'Free Throw [123] of [123]')&(f.PLAYER1_ID>0)&~f.duplicated(['GAME_ID','EVENTNUM'],keep=False)
    f['start']=(f.pos==1)|(f.pos==0)|(f.GAME_ID!=f.GAME_ID.shift())|(f.PLAYER1_ID!=f.PLAYER1_ID.shift())|(f.PERIOD!=f.PERIOD.shift())|(f.PCTIMESTRING!=f.PCTIMESTRING.shift()); f['trip']=f.start.cumsum()
    g=f.groupby('trip',sort=False); ok=g.validrow.all()&(g.pos.min()==1)&(g.pos.max()==g.size())&(g['size'].min()==g.size())&(g['size'].max()==g.size())&(g.pos.nunique()==g.size()); f['valid']=f.trip.map(ok)
    clock=f.PCTIMESTRING.str.split(':',expand=True).astype(int); f['elapsed']=np.where(f.PERIOD<=4,f.PERIOD*720,2880+(f.PERIOD-4)*300)-clock[0]*60-clock[1]
    f['runid']=((f.GAME_ID!=f.GAME_ID.shift())|(f.PLAYER1_ID!=f.PLAYER1_ID.shift())|~f.valid|~f.valid.shift(fill_value=False)).cumsum()
    q=f[f.valid].copy(); q['trip']=q.trip+year*1000000; q['runid']=q.runid+year*1000000
    audit.append(dict(season=year,games=int(games),raw=raw,kept=len(q),trips=int(q.trip.nunique()),players=int(q.PLAYER1_ID.nunique()),lane_clock_rows=int(f.bad.sum())))
    parts.append(q[['season','GAME_ID','PLAYER1_ID','PLAYER1_NAME','EVENTNUM','PERIOD','PCTIMESTRING','elapsed','trip','runid','pos','size','made']])
f=pd.concat(parts,ignore_index=True); f.to_csv(OUT/'clean_free_throws.csv.gz',index=False)
y=f.made.to_numpy(); n=len(f); ix=np.arange(n); same=f.runid.eq(f.runid.shift()).to_numpy(); w=same&f.trip.eq(f.trip.shift()).to_numpy(); b=same&~w; gap=f.elapsed.diff().to_numpy(); halftime=(f.PERIOD.to_numpy()>=3)&(f.PERIOD.shift().to_numpy()<=2)
mask={'Within: 1 to 2 (two-shot)':w&(f['size'].to_numpy()==2),'Between trips':b,'Within: all':w,'Within: 1 to 2 (three-shot)':w&(f['size'].to_numpy()==3)&(f.pos.to_numpy()==2),'Within: 2 to 3':w&(f.pos.to_numpy()==3)}
for lo,hi,label in [(0,120,'0-2 min'),(120,300,'2-5 min'),(300,600,'5-10 min'),(600,np.inf,'10+ min')]: mask[label]=b&(gap>=lo)&(gap<hi)&~halftime
configs=[(label,ix[m],1) for label,m in mask.items()]
for k in (2,3): configs.append((f'{k}-shot streak (same game)',ix[f.runid.eq(f.runid.shift(k)).to_numpy()],k))
def stats(a):
    rows=[]
    for name,j,k in configs:
        p=np.ones(len(j),bool); q=p.copy()
        for h in range(1,k+1): p &= a[j-h]==1; q &= a[j-h]==0
        v=a[j]; nm=int(p.sum()); nf=int(q.sum()); pm=float(v[p].mean()); pf=float(v[q].mean()); rows.append((pm,pf,nm,nf,pm-pf))
    return np.array(rows)
obs=stats(y)
def blocks(keys):
    by={}
    for idx in f.groupby(keys,sort=False).indices.values():
        if len(idx)>1 and 0<y[idx].sum()<len(idx): by.setdefault(len(idx),[]).append(idx)
    return [np.stack(v) for v in by.values()]
def simulate(keys,seed,R=999):
    rng=np.random.default_rng(seed); mats=blocks(keys); res=np.empty((R,len(configs)+1))
    for r in range(R):
        a=y.copy()
        for m in mats:
            order=rng.random(m.shape).argsort(axis=1); a[m]=y[np.take_along_axis(m,order,axis=1)]
        z=stats(a)[:,-1]; res[r,:-1]=z; res[r,-1]=z[0]-z[1]
    return res
s=simulate(['season','PLAYER1_ID','size','pos'],412); g=simulate(['GAME_ID','PLAYER1_ID','size','pos'],413)
observed=np.r_[obs[:,-1],obs[0,-1]-obs[1,-1]]; rows=[]
np.savez_compressed(OUT/'null_draws.npz',season=s,game=g,observed=observed,labels=np.array([c[0] for c in configs]+['Within two-shot minus between']))  # for hot_hand_figures.py
for i,name in enumerate([c[0] for c in configs]+['Within two-shot minus between']):
    row=dict(context=name,raw=float(observed[i]))
    if i<len(obs): row.update(after_make=obs[i,0],after_miss=obs[i,1],n_make=int(obs[i,2]),n_miss=int(obs[i,3]))
    for label,z in [('season',s),('game',g)]:
        v=z[:,i]; mu=v.mean(); row.update({label+'_null':float(mu),label+'_adjusted':float(observed[i]-mu),label+'_p_two':float(min(1,2*min((1+np.sum(v>=observed[i]))/(len(v)+1),(1+np.sum(v<=observed[i]))/(len(v)+1)))),label+'_null_lo':float(np.quantile(v,.025)),label+'_null_hi':float(np.quantile(v,.975))})
    rows.append(row)
j=ix[same]; X=f.iloc[j][['PLAYER1_ID','size','pos']].astype(str).reset_index(drop=True); X['context']=np.where(w[j],'within','between'); X['history']=X.context+'_'+pd.Series(y[j-1]).astype(str); tr=f.season.to_numpy()[j]<2024; te=~tr
pred=[]
for cols in [['PLAYER1_ID','size','pos','context'],['PLAYER1_ID','size','pos','context','history']]:
    enc=OneHotEncoder(handle_unknown='ignore'); train=enc.fit_transform(X.loc[tr,cols]); test=enc.transform(X.loc[te,cols]); model=LogisticRegression(C=1,max_iter=500,solver='lbfgs').fit(train,y[j][tr]); p=model.predict_proba(test)[:,1]; pred.append(dict(model='history' if 'history' in cols else 'independent',n=int(te.sum()),log_loss=log_loss(y[j][te],p),brier=brier_score_loss(y[j][te],p)))
result=dict(audit=audit,players=int(f.PLAYER1_ID.nunique()),attempts=n,trips=int(f.trip.nunique()),overall=float(y.mean()),rows=rows,prediction=pred,permutations=999)
(OUT/'results.json').write_text(json.dumps(result,indent=2)); pd.DataFrame(rows).to_csv(OUT/'results.csv',index=False)
print(json.dumps(result,indent=2))
