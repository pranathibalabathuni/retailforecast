"""Demand forecasting under each price representation (Sold Qty stays the target; availability is never used).
Variants (all HistGB-Poisson, tuned demand hyper-parameters, trained on train+val, scored on the identical test period):
 A0 actual hist price only | A1 actual hist + planned price | B3 detrended hist + trend features | B4 detrended hist (no trend features)
 B1 detrended hist + trend features + planned P | B2 detrended hist + planned P (no trend features) | B3n = B3 without weather (weather-contribution test)
'planned price' is scored twice: with the ACTUAL price at the target date (oracle upper bound) and with the PREDICTED price from that mode's own price model."""
import numpy as np, pandas as pd, json, joblib, time, os, sys
from modeling_core import *
from price_representation import *
log=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True)
B=Base(); cfg=json.load(open(O+'price_trend_config.json')); rep=PriceRep(B,cfg['method']); best=json.load(open(O+'best_params_demand.json'))
def base_f(X,w='nonlinear'): return CAL+IDS+HIST_D+HIST_S+wcols(X,w)
VAR={'B1 Detrended: hist + trend + planned P':lambda X:base_f(X)+PRICE_DT_HIST+TREND_FEATS+['p_target','p_target_vs_last'],
     'B2 Detrended: hist + planned P (no trend features)':lambda X:base_f(X)+PRICE_DT_HIST+['p_target','p_target_vs_last'],
     'B3 Detrended: hist + trend (no planned price)':lambda X:base_f(X)+PRICE_DT_HIST+TREND_FEATS,
     'B4 Detrended: hist only (no trend features)':lambda X:base_f(X)+PRICE_DT_HIST,
     'B3n Detrended: hist + trend, NO weather':lambda X:base_f(X,'none')+PRICE_DT_HIST+TREND_FEATS}
def best_dt_price(h):
    T=pd.read_pickle(O+f'price_dt_predictions_h{h}.pkl'); v=T[(T.split=='validation')&T.evaluable]; cands={c:np.abs(v[c]-v.y_mrp).mean() for c in T.columns if c.startswith('pred_') or c.startswith('bl_')}; c=min(cands,key=cands.get)
    P=T['predP_'+c[5:]] if c.startswith('pred_') else (T[c]-T.trend_fc+T.adj_const); return c,P,T
def wape_(y,p): return float(np.abs(p-y).sum()/np.abs(y).sum()*100)
def run(hs=None):
    rows=[]; hs=hs or HZ
    if os.path.exists(O+'demand_price_mode_comparison.csv'): rows=[r for r in pd.read_csv(O+'demand_price_mode_comparison.csv').to_dict('records') if r['horizon'] not in hs]
    for h in hs:
        X=rep.add_features(B.build(h,'nonlinear'),h); tr,va,te=split_masks(X); ok=(X.y_sold>=0).values; y=X.y_sold.values; hi=np.quantile(y[tr&ok],0.9); m=te&ok
        cname,Pp,Tpr=best_dt_price(h); log('h',h,'best detrended price model:',cname)
        Ppred=Pp.reindex(X.index).values   # predicted P at target (only val/test rows are filled)
        out=X.loc[m,['date','store','item','series_id','y_sold']].copy(); out['category']=X.loc[m,'cat_code']
        def add(label,price_input,p): 
            out[f'{label}|{price_input}']=p; rows.append(dict(horizon=h,variant=label,price_input=price_input,representation='Actual price' if label.startswith('A') else 'Positive adjusted detrended',**metrics(y[m],p,hi_thr=hi)))
        # ---- actual-price variants from the already-trained models
        a0=joblib.load(O+f'models/demand_HistGB_Poisson_h{h}.joblib'); add('A0 Actual: hist price only (no planned price)','none',np.maximum(a0['model'].predict(X.loc[m,a0['features']]),0))
        X1=B.build(h,'nonlinear',planned_price=True); a1=joblib.load(O+f'models/demand_HistGB_plannedprice_h{h}.joblib'); X1m=X1.loc[m].copy()
        add('A1 Actual: hist + planned price','oracle: actual MRP at target',np.maximum(a1['model'].predict(X1m[a1['features']]),0))
        An=pd.read_pickle(O+f'price_predictions_h{h}.pkl'); An=An[An.split=='test'].set_index(['date','series_id'])['bl_Naive (last observed MRP)']; key=pd.MultiIndex.from_arrays([X1m.date,X1m.series_id]); X1m['mrp_target']=An.reindex(key).values; X1m['mrp_target_vs_last']=X1m.mrp_target/X1m.mrp_last-1
        add('A1 Actual: hist + planned price','predicted (Naive = actual-mode selected)',np.maximum(a1['model'].predict(X1m[a1['features']]),0))
        # ---- detrended variants: train on train+val, test
        for label,ff in VAR.items():
            f=ff(X); fit_mask=(tr|va)&ok; mod=make_hgb('poisson',**best['hgb']).fit(X.loc[fit_mask,f],y[fit_mask]); joblib.dump(dict(model=mod,features=f,horizon=h,variant=label,trend_method=rep.method),O+f"models/demand_dt_{label.split(' ')[0]}_h{h}.joblib",compress=3)
            if label.startswith(('B1','B2')):
                add(label,'oracle: actual price at target (P)',np.maximum(mod.predict(X.loc[m,f]),0)); Xp=X.loc[m].copy(); Xp['p_target']=Ppred[np.where(m)[0]]; Xp['p_target_vs_last']=Xp.p_target-Xp.p_last
                add(label,'predicted P (this mode price model: '+cname+')',np.maximum(mod.predict(Xp[f]),0))
                if label.startswith('B1'):   # split-conformal 90% half-width from a TRAIN-ONLY fit scored on validation rows (predicted P)
                    mtr=make_hgb('poisson',**best['hgb']).fit(X.loc[tr&ok,f],y[tr&ok]); vm=va&ok; Xv=X.loc[vm].copy(); Xv['p_target']=Ppred[np.where(vm)[0]]; Xv['p_target_vs_last']=Xv.p_target-Xv.p_last
                    qv=conformal_scale(y[vm],np.maximum(mtr.predict(Xv[f]),0)); joblib.dump(dict(model=mod,features=f,horizon=h,variant=label,trend_method=rep.method,conformal_q90=qv),O+f"models/demand_dt_B1_h{h}.joblib",compress=3)
            else: add(label,'none',np.maximum(mod.predict(X.loc[m,f]),0))
            log('h',h,label,'WAPE',round([r for r in rows if r['variant']==label][-1]['WAPE'],3))
        out.to_pickle(O+f'demand_price_mode_preds_h{h}.pkl'); pd.DataFrame(rows).to_csv(O+'demand_price_mode_comparison.csv',index=False)
    print(pd.DataFrame(rows).pivot_table(index=['variant','price_input'],columns='horizon',values='WAPE').round(2).to_string()); log('DONE demand price modes')
if __name__=='__main__': run([int(a) for a in sys.argv[1:]] or None)
