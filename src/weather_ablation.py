"""Part 13: weather ablation (Paper 1 style). A none | B current | C +lags/rolling | D +nonlinear.
Two weather conventions: 'origin' (STRICT - only weather observed up to forecast origin) and 'target' (SCENARIO - weather on/before the target date treated as a perfect forecast; optimistic upper bound).
Identical chronological splits, identical hyper-parameters, identical rows. Paired week-block bootstrap for uncertainty."""
import numpy as np, pandas as pd, json, time
from modeling_core import *
from config import O; log=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True)
B=Base(); best=json.load(open(O+'best_params_demand.json')); H=[1,7,14,30]
def fit_pred(X,tr,va,te,f,seed=0,val=False):
    ok=(X.y_sold>=0).values; y=X.y_sold.values
    if val: m=make_hgb('poisson',random_state=seed,**best['hgb']).fit(X.loc[tr&ok,f],y[tr&ok]); return np.maximum(m.predict(X.loc[va&ok,f]),0),(va&ok)
    m=make_hgb('poisson',random_state=seed,**best['hgb']).fit(X.loc[(tr|va)&ok,f],y[(tr|va)&ok]); return np.maximum(m.predict(X.loc[te&ok,f]),0),(te&ok)
def main():
    rows=[]; preds={}
    for h in H:
        Xo=B.build(h,'nonlinear','origin'); Xt=B.build(h,'nonlinear','target'); tr,va,te=split_masks(Xo)
        for conv,X in [('origin (strict)',Xo),('target (perfect-forecast scenario)',Xt)]:
            for lvl,name in [('none','A: no weather'),('current','B: current weather'),('shifted','C: + lagged/rolling'),('nonlinear','D: + nonlinear')]:
                if lvl=='none' and conv.startswith('target'): continue
                f=demand_features(X,lvl); t0=time.time(); p,mask=fit_pred(X,tr,va,te,f); y=X.y_sold.values[mask]
                key=(h,conv,name); preds[key]=(p,mask); rows.append(dict(horizon=h,convention=conv,model=name,n_features=len(f),split='test',**metrics(y,p)))
                if h in (1,7):
                    pv,mv=fit_pred(X,tr,va,te,f,val=True); rows.append(dict(horizon=h,convention=conv,model=name,n_features=len(f),split='validation',**metrics(X.y_sold.values[mv],pv)))
                log(h,conv,name,round(time.time()-t0,1),'s WAPE',round(rows[-1]['WAPE'],3))
        # keep tables for breakdowns (test rows)
        te_ok=te&(Xo.y_sold>=0).values; T=Xo.loc[te_ok,['date','store','item','y_sold','cat_code']].copy()
        for (hh,conv,name),(p,mask) in list(preds.items()):
            if hh==h: T[f'{conv[:6]}|{name[:1]}']=p
        T.to_pickle(O+f'ablation_predictions_h{h}.pkl'); pd.DataFrame(rows).to_csv(O+'ablation_results.csv',index=False)
    # seed stability at h=1 (A vs D origin and D target)
    Xo=B.build(1,'nonlinear','origin'); Xt=B.build(1,'nonlinear','target'); tr,va,te=split_masks(Xo); sr=[]
    for seed in [1,2,3]:
        for nm,X,l in [('A',Xo,'none'),('D origin',Xo,'nonlinear'),('D target',Xt,'nonlinear')]:
            p,mask=fit_pred(X,tr,va,te,demand_features(X,l),seed=seed); sr.append(dict(seed=seed,model=nm,**metrics(X.y_sold.values[mask],p)))
    pd.DataFrame(sr).to_csv(O+'ablation_seed_stability.csv',index=False); log('DONE ablation')
if __name__=='__main__': main()
