"""Phase 7 + 10 (price part): MRP forecasting. Target is modelled as log(MRP_t / last observed MRP at origin) -> predicted MRP = last * exp(pred).
Baselines: naive (last observed MRP), seasonal naive (same weekday), 28-day moving average."""
import numpy as np, pandas as pd, json, joblib, time, itertools, random
from modeling_core import *
from config import O; log=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True)
B=Base(); H=[1,7,14,30]
item_mean=B.df[B.df.Date<=SPLIT['train_end']].groupby('Item Name').MRP.mean()
def prep(h):
    X=B.build(h,'nonlinear'); tr,va,te=split_masks(X); base=X.mrp_last.fillna(X.item.map(item_mean)).fillna(item_mean.mean()).values; return X,tr,va,te,base
def tune():
    X,tr,va,te,base=prep(1); f=price_features(X,'nonlinear'); r=np.log(X.y_mrp.values/base); rng=random.Random(11); best={}; res=[]
    gh=dict(learning_rate=[.03,.06,.1],max_leaf_nodes=[15,31,63],min_samples_leaf=[20,40,80],l2_regularization=[0,1,10],max_features=[.5,.7,1.0],max_iter=[150,250,400]); gr=dict(max_depth=[10,14,18],min_samples_leaf=[5,10,20],max_features=[.2,.33,.5])
    for name,grid,mk,n in [('hgb',gh,lambda **k:make_hgb('squared_error',**k),8),('rf',gr,make_rf,5)]:
        combos=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]; rng.shuffle(combos); sc=[]
        for c in combos[:n]:
            m=mk(**c).fit(X.loc[tr,f],r[tr]); p=base[va]*np.exp(m.predict(X.loc[va,f])); mae=np.abs(p-X.y_mrp.values[va]).mean(); sc.append((mae,c)); res.append(dict(model=name,**c,val_MAE_h1=mae)); log(name,c,round(mae,4))
        best[name]=min(sc,key=lambda z:z[0])[1]
    pd.DataFrame(res).to_csv(O+'tuning_price.csv',index=False); json.dump(best,open(O+'best_params_price.json','w')); return best
def run(hs=None):
    import os,sys
    try: best=json.load(open(O+'best_params_price.json'))
    except Exception: best=tune()
    hs=hs or H; allm=[]
    if os.path.exists(O+'price_model_comparison.csv'): allm=[r for r in pd.read_csv(O+'price_model_comparison.csv').to_dict('records') if r['horizon'] not in hs]
    for h in hs:
        X,tr,va,te,base=prep(h); f=price_features(X,'nonlinear'); y=X.y_mrp.values; r=np.log(y/base); chg=(y!=X.mrp_last.values)&~np.isnan(X.mrp_last.values)
        mods={'HistGB (tuned)':lambda:make_hgb('squared_error',**best['hgb']),'RandomForest (tuned)':lambda:make_rf(**best['rf']),'Ridge-ARX':make_ridge}
        P={'validation':{},'test':{}}; Q={}
        for nm,mk in mods.items():
            m=mk().fit(X.loc[tr,f],r[tr]); pv=base[va]*np.exp(m.predict(X.loc[va,f])); P['validation'][nm]=pv; Q[nm]=float(np.quantile(np.abs(y[va]-pv)/base[va],0.9))
            m2=mk().fit(X.loc[tr|va,f],r[tr|va]); P['test'][nm]=base[te]*np.exp(m2.predict(X.loc[te,f]))
            joblib.dump(dict(model=m2,features=f,horizon=h,conformal_q90_rel=Q[nm],params=best),O+f"models/price_{nm.split(' ')[0].replace('-','_')}_h{h}.joblib",compress=3)
            log('price h',h,nm,'val MAE',round(np.abs(pv-y[va]).mean(),3))
        bl={'Naive (last observed MRP)':base,'Seasonal naive (same weekday)':X.mrp_same_dow.fillna(pd.Series(base)).values,'Moving average 28d':X.mrp_ma28.fillna(pd.Series(base)).values}
        for split,mask in [('validation',va),('test',te)]:
            for nm,p in P[split].items():
                allm.append(dict(horizon=h,split=split,model=nm,type='ML',**metrics(y[mask],p,mape=True),MAE_changed_rows=np.abs(p-y[mask])[chg[mask]].mean(),share_changed=chg[mask].mean()))
            for nm,p in bl.items():
                p=np.asarray(p)[mask]; allm.append(dict(horizon=h,split=split,model=nm,type='baseline',**metrics(y[mask],p,mape=True),MAE_changed_rows=np.abs(p-y[mask])[chg[mask]].mean(),share_changed=chg[mask].mean()))
        sel=va|te; T=X.loc[sel,['date','store','item','series_id','y_mrp','h']].copy(); T['split']=np.where(va[sel],'validation','test'); T['mrp_last']=base[sel]
        for nm in mods:
            T['pred_'+nm]=np.where(va[sel],pd.Series(P['validation'][nm],index=X.index[va]).reindex(X.index[sel]).values,pd.Series(P['test'][nm],index=X.index[te]).reindex(X.index[sel]).values)
            w=Q[nm]*base[sel]; T['lo_'+nm]=T['pred_'+nm]-w; T['hi_'+nm]=T['pred_'+nm]+w
        for nm,p in bl.items(): T['bl_'+nm]=np.asarray(p)[sel]
        T.to_pickle(O+f'price_predictions_h{h}.pkl'); pd.DataFrame(allm).to_csv(O+'price_model_comparison.csv',index=False)
    M=pd.DataFrame(allm); pd.set_option('display.width',250); print(M[M.split=='test'].round(3).to_string(index=False)); log('DONE price')
if __name__=='__main__':
    import sys; run([int(a) for a in sys.argv[1:]] or None)
