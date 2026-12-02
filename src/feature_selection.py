"""Empirically guided weather feature selection (Paper 2 spirit). Selection uses TRAIN rows only; evidence = date-level Spearman correlation of each weather feature with
the train residual demand (log1p(sold) - log1p(28d moving average)), block-permutation (circular shift) p-values, BH-FDR. Selected set is compared with 'all weather' on validation and test."""
import numpy as np, pandas as pd, json, time
from scipy import stats
from stats_utils import bh_fdr
from modeling_core import *
from config import O; rng=np.random.default_rng(5); log=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True)
def select(X,tr,ok,cols,nperm=300,q=0.10):
    r=np.log1p(X.y_sold.clip(lower=0))-np.log1p(X.sold_ma28.fillna(X.sold_expanding_mean)); m=tr&ok&r.notna().values
    D=pd.DataFrame({'date':X.date[m].values,'r':r[m].values}).groupby('date').r.mean(); idx=pd.to_datetime(D.index); rows=[]
    Wd=X.loc[m,['date']+cols].groupby('date')[cols].mean().reindex(D.index)
    for c in cols:
        x=Wd[c].values; ok2=~np.isnan(x); a,b=x[ok2],D.values[ok2]
        if len(a)<100 or np.std(a)==0: continue
        rho=stats.spearmanr(a,b)[0]; null=[abs(stats.spearmanr(np.roll(a,rng.integers(20,len(a)-20)),b)[0]) for _ in range(nperm)]; rows.append(dict(feature=c,rho=rho,p=(1+sum(n>=abs(rho) for n in null))/(nperm+1)))
    R=pd.DataFrame(rows); R['q']=bh_fdr(R.p.values); return R,[c for c in R.feature[R.q<q]]
def main():
    best=json.load(open(O+'best_params_demand.json')); B=Base(); out=[]; sel_tab=[]
    for h in [1,7]:
        X=B.build(h,'nonlinear'); tr,va,te=split_masks(X); ok=(X.y_sold>=0).values; wf=wcols(X,'nonlinear'); R,sel=select(X,tr,ok,wf); R['horizon']=h; sel_tab.append(R); log('h',h,'selected',len(sel),'of',len(wf),sel[:8])
        base_f=demand_features(X,'none'); y=X.y_sold.values
        for nm,f in [('A: no weather',base_f),('All weather (D)',base_f+wf),('Evidence-selected weather (train-only, FDR q<0.10)',base_f+sel)]:
            m1=make_hgb('poisson',**best['hgb']).fit(X.loc[tr&ok,f],y[tr&ok]); pv=np.maximum(m1.predict(X.loc[va&ok,f]),0)
            m2=make_hgb('poisson',**best['hgb']).fit(X.loc[(tr|va)&ok,f],y[(tr|va)&ok]); pt=np.maximum(m2.predict(X.loc[te&ok,f]),0)
            out.append(dict(horizon=h,set=nm,n_weather=len(f)-len(base_f),val_WAPE=metrics(y[va&ok],pv)['WAPE'],test_WAPE=metrics(y[te&ok],pt)['WAPE'],test_MAE=metrics(y[te&ok],pt)['MAE'])); log(out[-1])
    pd.concat(sel_tab).to_csv(O+'feature_selection_weather.csv',index=False); pd.DataFrame(out).to_csv(O+'feature_selection_comparison.csv',index=False)
if __name__=='__main__': main()
