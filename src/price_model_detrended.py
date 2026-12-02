"""Mode B price forecasting: positive adjusted detrended price P. Independent tuning/training/validation per representation.
Models: RandomForest, HistGradientBoosting, Ridge-ARX + baselines (detrended persistence, seasonal naive, MA28). SARIMA/SARIMAX/XGBoost/CatBoost/LightGBM/LSTM: not run for the reported results (see optional_backends.py).
All metrics are computed in ACTUAL-price units after reconstruction (MRP_hat = TrendForecast + P_hat - c) so the two modes are directly comparable."""
import numpy as np, pandas as pd, json, joblib, time, itertools, random, os, sys
from modeling_core import *
from price_representation import *
log=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True)
B=Base(); cfg=json.load(open(O+'price_trend_config.json')); rep=PriceRep(B,cfg['method'])
FEATS=lambda X: CAL+IDS+HIST_D+HIST_S+PRICE_DT_HIST+TREND_FEATS+wcols(X,'nonlinear')
def prep(h):
    X=rep.add_features(B.build(h,'nonlinear'),h); tr,va,te=split_masks(X); ok=(X.y_P.notna()&X.trend_fc.notna()).values; return X,tr,va,te,ok
def tune():
    X,tr,va,te,ok=prep(1); f=FEATS(X); rng=random.Random(21); best={}; res=[]
    gh=dict(learning_rate=[.03,.06,.1],max_leaf_nodes=[15,31,63],min_samples_leaf=[20,40,80],l2_regularization=[0,1,10],max_features=[.5,.7,1.0],max_iter=[150,250,400]); gr=dict(max_depth=[10,14,18],min_samples_leaf=[5,10,20],max_features=[.2,.33,.5])
    for name,grid,mk,n in [('hgb',gh,lambda **k:make_hgb('squared_error',**k),6),('rf',gr,make_rf,3)]:
        combos=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]; rng.shuffle(combos); sc=[]
        for c in combos[:n]:
            m=mk(**c).fit(X.loc[tr&ok,f],(X.y_P-X.p_last)[tr&ok]); mae=np.abs(X.p_last[va&ok]+m.predict(X.loc[va&ok,f])-X.y_P[va&ok]).mean(); sc.append((mae,c)); res.append(dict(model=name,**c,val_MAE_h1=mae)); log(name,c,round(mae,4))
        best[name]=min(sc,key=lambda z:z[0])[1]
    pd.DataFrame(res).to_csv(O+'tuning_price_detrended.csv',index=False); json.dump(best,open(O+'best_params_price_dt.json','w')); return best
def mt(y,p,P=None,Pt=None):
    m=metrics(y,p,mape=True); m['n_recon_nonpositive']=int((np.asarray(p)<=0).sum())
    if Pt is not None: m['WAPE_in_P_units']=float(np.abs(np.asarray(Pt)-np.asarray(P)).sum()/np.abs(np.asarray(Pt)).sum()*100)
    return m
def run(hs=None):
    best=json.load(open(O+'best_params_price_dt.json')) if os.path.exists(O+'best_params_price_dt.json') else tune(); hs=hs or HZ; allm=[]
    if os.path.exists(O+'price_representation_comparison.csv'): allm=[r for r in pd.read_csv(O+'price_representation_comparison.csv').to_dict('records') if r['horizon'] not in hs]
    for h in hs:
        X,tr,va,te,ok=prep(h); f=FEATS(X); y=X.y_mrp.values; yP=X.y_P.values; pl=X.p_last.values
        mods={'HistGB (tuned)':lambda:make_hgb('squared_error',**best['hgb']),'RandomForest (tuned)':lambda:make_rf(**best['rf']),'Ridge-ARX':make_ridge}; PV={};PT={};Q={}
        for nm,mk in mods.items():
            t0=time.time(); m=mk().fit(X.loc[tr&ok,f],(yP-pl)[tr&ok]); PV[nm]=pl[va]+m.predict(X.loc[va,f]); _,rv=rep.reconstruct(PV[nm],X.loc[va]); Q[nm]=float(np.nanquantile(np.abs(rv-y[va])[ok[va]]/X.trend_level[va].values[ok[va]].clip(1),0.9))
            m2=mk().fit(X.loc[(tr|va)&ok,f],(yP-pl)[(tr|va)&ok]); PT[nm]=pl[te]+m2.predict(X.loc[te,f])
            joblib.dump(dict(model=m2,features=f,horizon=h,conformal_q90_rel_trend=Q[nm],trend_method=rep.method,target='positive adjusted detrended price P modelled as residual on persistence: P_hat = p_last + f(x)',params=best),O+f"models/price_dt_{nm.split(' ')[0].replace('-','_')}_h{h}.joblib",compress=3)
            log('dt price h',h,nm,round(time.time()-t0),'s val MAE',round(np.nanmean(np.abs(rv-y[va])[ok[va]]),3))
        bl={'Detrended persistence (P = last P)':X.p_last.values,'Detrended seasonal naive (same weekday)':X.p_same_dow.fillna(X.p_last).values,'Detrended moving average 28d':X.p_ma28.fillna(X.p_last).values}
        sel=va|te; T=X.loc[sel,['date','store','item','series_id','y_mrp','y_P','trend_fc','adj_const','p_last','mrp_last','h']].copy(); T['split']=np.where(va[sel],'validation','test'); T['evaluable']=ok[sel]
        for split,mask,PP in [('validation',va,PV),('test',te,PT)]:
            e=ok[mask]
            for nm,pP in PP.items():
                _,rec=rep.reconstruct(pP,X.loc[mask]); allm.append(dict(horizon=h,split=split,representation='Positive adjusted detrended',model=nm,type='ML',coverage_evaluable=float(ok[mask].mean()),n_P_hat_nonpositive=int((pP[e]<=0).sum()),n_target_P_nonpositive=int((yP[mask][e]<=0).sum()),**mt(y[mask][e],rec[e],pP[e],yP[mask][e])))
            for nm,pP in bl.items():
                _,rec=rep.reconstruct(np.asarray(pP)[mask],X.loc[mask]); allm.append(dict(horizon=h,split=split,representation='Positive adjusted detrended',model=nm,type='baseline',coverage_evaluable=float(ok[mask].mean()),n_P_hat_nonpositive=int((np.asarray(pP)[mask][e]<=0).sum()),n_target_P_nonpositive=int((yP[mask][e]<=0).sum()),**mt(y[mask][e],rec[e],np.asarray(pP)[mask][e],yP[mask][e])))
        for nm in mods:
            P_=np.where(va[sel],pd.Series(PV[nm],index=X.index[va]).reindex(X.index[sel]).values,pd.Series(PT[nm],index=X.index[te]).reindex(X.index[sel]).values); T['predP_'+nm]=P_; rec=T.trend_fc.values+P_-T.adj_const.values; T['pred_'+nm]=rec; w=Q[nm]*X.trend_level[sel].values.clip(1); T['lo_'+nm]=rec-w; T['hi_'+nm]=rec+w
        for nm,pP in bl.items(): T['bl_'+nm]=T.trend_fc.values+np.asarray(pP)[sel]-T.adj_const.values
        T.to_pickle(O+f'price_dt_predictions_h{h}.pkl')
        # ACTUAL-mode models re-scored on the SAME evaluable rows (like-for-like)
        A=pd.read_pickle(O+f'price_predictions_h{h}.pkl'); A=A.merge(T[['date','series_id','evaluable']],on=['date','series_id'],how='inner')
        for split in ['validation','test']:
            a=A[(A.split==split)&A.evaluable]
            for c in [c for c in a.columns if c.startswith('pred_')]: allm.append(dict(horizon=h,split=split,representation='Actual price',model=c[5:],type='ML',coverage_evaluable=float(len(a)/max(((T.split==split)).sum(),1)),n_P_hat_nonpositive=np.nan,n_target_P_nonpositive=np.nan,**mt(a.y_mrp,a[c])))
            for c in [c for c in a.columns if c.startswith('bl_')]: allm.append(dict(horizon=h,split=split,representation='Actual price',model=c[3:],type='baseline',coverage_evaluable=np.nan,n_P_hat_nonpositive=np.nan,n_target_P_nonpositive=np.nan,**mt(a.y_mrp,a[c])))
        pd.DataFrame(allm).to_csv(O+'price_representation_comparison.csv',index=False)
    M=pd.DataFrame(allm); print(M[M.split=='test'].pivot_table(index=['representation','model'],columns='horizon',values='MAE').round(3).to_string()); log('DONE price detrended')
if __name__=='__main__': run([int(a) for a in sys.argv[1:]] or None)
