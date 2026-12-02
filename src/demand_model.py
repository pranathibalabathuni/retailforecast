"""Phase 8 + 10 (demand part): demand forecasting, chronological validation, tuning, baselines, conformal intervals.
Target = observed Sold Qty (>=0). Negative records are excluded from the TARGET only. Availability is NOT used anywhere here."""
import numpy as np, pandas as pd, json, joblib, time, itertools, random, sys
from modeling_core import *
from config import O; log=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True)
B=Base(); SBA=croston_states(B,0.1,True)
H=[1,7,14,30]
def prep(h,planned=False):
    X=B.build(h,'nonlinear',planned_price=planned); tr,va,te=split_masks(X); ok=(X.y_sold>=0).values; return X,tr&ok,va&ok,te&ok
def tune():
    X,tr,va,te=prep(1); f=demand_features(X,'nonlinear'); rng=random.Random(7); best={}
    grid_h=dict(learning_rate=[.03,.06,.1],max_leaf_nodes=[15,31,63],min_samples_leaf=[20,40,80],l2_regularization=[0,1,10],max_features=[.5,.7,1.0],max_iter=[150,250,400])
    grid_r=dict(max_depth=[10,14,18],min_samples_leaf=[5,10,20],max_features=[.2,.33,.5])
    res=[]
    for name,grid,mk,n in [('hgb',grid_h,lambda **k:make_hgb('poisson',**k),8),('rf',grid_r,make_rf,5)]:
        combos=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]; rng.shuffle(combos); sc=[]
        for c in combos[:n]:
            t0=time.time(); m=mk(**c).fit(X.loc[tr,f],X.loc[tr,'y_sold']); w=metrics(X.loc[va,'y_sold'],m.predict(X.loc[va,f]))['WAPE']; sc.append((w,c)); res.append(dict(model=name,**c,val_WAPE_h1=w,secs=time.time()-t0)); log(name,c,round(w,3))
        best[name]=min(sc,key=lambda z:z[0])[1]
    pd.DataFrame(res).to_csv(O+'tuning_demand.csv',index=False); json.dump(best,open(O+'best_params_demand.json','w')); return best
def run():
    try: best=json.load(open(O+'best_params_demand.json'))
    except Exception: best=tune()
    log('best params',best)
    allm=[]; hi=None; summary={}
    for h in H:
        X,tr,va,te=prep(h); f=demand_features(X,'nonlinear'); hi=np.quantile(X.loc[tr,'y_sold'],0.9); y=X.y_sold.values
        mods={'HistGB-Poisson (tuned)':lambda:make_hgb('poisson',**best['hgb']),'RandomForest (tuned)':lambda:make_rf(**best['rf']),'Ridge-ARX':make_ridge}
        P_val={}; P_te={}; Q={}
        for nm,mk in mods.items():
            t0=time.time(); m=mk().fit(X.loc[tr,f],y[tr]); p=np.maximum(m.predict(X.loc[va,f]),0); P_val[nm]=p; Q[nm]=conformal_scale(y[va],p)
            m2=mk().fit(X.loc[tr|va,f],y[tr|va]); P_te[nm]=np.maximum(m2.predict(X.loc[te,f]),0)
            joblib.dump(dict(model=m2,features=f,horizon=h,conformal_q90=Q[nm],params=best),O+f"models/demand_{nm.split(' ')[0].replace('-','_')}_h{h}.joblib",compress=3)
            log('h',h,nm,round(time.time()-t0,1),'s val WAPE',round(metrics(y[va],p)['WAPE'],2))
        bl=baselines(B,X,h,SBA)
        for split,mask,P in [('validation',va,P_val),('test',te,P_te)]:
            for nm,p in P.items(): allm.append(dict(horizon=h,split=split,model=nm,type='ML',**metrics(y[mask],p,hi_thr=hi)))
            for nm,p in bl.items(): allm.append(dict(horizon=h,split=split,model=nm,type='baseline',**metrics(y[mask],np.asarray(p)[mask],hi_thr=hi)))
        # prediction table for downstream evaluation (test + val rows)
        sel=va|te; T=X.loc[sel,['date','store','item','series_id','y_sold','h']].copy(); T['split']=np.where(va[sel],'validation','test')
        for nm in mods: 
            T['pred_'+nm]=np.where(va[sel],pd.Series(P_val[nm],index=X.index[va]).reindex(X.index[sel]).values,pd.Series(P_te[nm],index=X.index[te]).reindex(X.index[sel]).values)
            q=Q[nm]; lo,hi_=interval(T['pred_'+nm].values,q); T['lo_'+nm]=lo; T['hi_'+nm]=hi_
        for nm,p in bl.items(): T['bl_'+nm]=np.asarray(p)[sel]
        T['category']=X.loc[sel,'cat_code'].values
        T.to_pickle(O+f'demand_predictions_h{h}.pkl')
        # variant with planned (target-date) MRP as feature -- used by the integrated pipeline
        Xp,trp,vap,tep=prep(h,planned=True); fp=demand_features(Xp,'nonlinear',True); yp=Xp.y_sold.values
        mv=make_hgb('poisson',**best['hgb']).fit(Xp.loc[trp,fp],yp[trp]); pv=np.maximum(mv.predict(Xp.loc[vap,fp]),0); qv=conformal_scale(yp[vap],pv)
        mf=make_hgb('poisson',**best['hgb']).fit(Xp.loc[trp|vap,fp],yp[trp|vap]); pt=np.maximum(mf.predict(Xp.loc[tep,fp]),0)
        joblib.dump(dict(model=mf,features=fp,horizon=h,conformal_q90=qv,params=best),O+f'models/demand_HistGB_plannedprice_h{h}.joblib',compress=3)
        allm.append(dict(horizon=h,split='validation',model='HistGB-Poisson + planned MRP (actual MRP)',type='ML',**metrics(yp[vap],pv,hi_thr=hi)))
        allm.append(dict(horizon=h,split='test',model='HistGB-Poisson + planned MRP (actual MRP)',type='ML',**metrics(yp[tep],pt,hi_thr=hi)))
        pd.DataFrame(allm).to_csv(O+'demand_model_comparison.csv',index=False)
    M=pd.DataFrame(allm); pd.set_option('display.width',250); print(M[M.split=='test'].round(3).to_string(index=False)); log('DONE demand')
if __name__=='__main__': run()
