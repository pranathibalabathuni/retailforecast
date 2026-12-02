"""Part 14: integrated price -> demand -> revenue forecasting (direct multi-horizon, no recursion, no future actuals).
Flow: price model forecasts MRP at the target date from history up to the origin; the demand model receives that PREDICTED MRP as 'planned price'
(plus origin-based weather; optionally a labelled weather SCENARIO via the target-weather model); revenue = predicted MRP x predicted Sold Qty (gross revenue, not profit).
CHANGE: price forecasts now use the best ML model (chosen on validation MAE among HistGB / RandomForest / Ridge_ARX). Baselines are never selected."""
import numpy as np, pandas as pd, joblib, json, os
from modeling_core import *
from config import O
BUCKETS=[(1,1),(7,7),(14,14),(30,30)]
def bucket(k): return 1 if k<=1 else 7 if k<=7 else 14 if k<=14 else 30
WEATHER_SCENARIOS=['Strict (observed weather up to origin only)','Seasonal normal (climatology)','Hot (+3 C, drier)','Rainy (heavy rain, humid, cloudy)','Dry (no rain, sunny)']
class Forecaster:
    def __init__(s):
        s.B=Base(); s.cache={}; s.item_mean=s.B.df[s.B.df.Date<=SPLIT['train_end']].groupby('Item Name').MRP.mean()
        s.last_date=s.B.dates[-1]
    def naive_q(s):
        if 'naive_q' not in s.cache:
            q={}
            for h in [1,7,14,30]:
                T=pd.read_pickle(O+f'price_predictions_h{h}.pkl'); v=T[T.split=='validation']; q[str(h)]=float(np.quantile(np.abs(v.y_mrp-v['bl_Naive (last observed MRP)'])/v.mrp_last.clip(lower=1e-6),0.9))
            s.cache['naive_q']=q; json.dump(q,open(O+'price_naive_conformal_q90.json','w'))
        return s.cache['naive_q']
    def model(s,name):
        if name not in s.cache: s.cache[name]=joblib.load(O+f'models/{name}.joblib')
        return s.cache[name]
    def sid(s,store,item):
        k=f'{store} | {item}'
        if k not in s.B.sidx: raise KeyError(f'No history for {k}')
        return s.B.sidx[k]
    def frame(s,sid,o,k):
        df=s.B.df; meta=df[df.si==sid].iloc[0]
        return pd.DataFrame({'si':[sid],'ti':[o+k],'Date':[s.B.dates[0]+pd.Timedelta(days=int(o+k))],'Store':[meta.Store],'Item Name':[meta['Item Name']],'Sold Qty':[np.nan],'MRP':[np.nan],'Supply Qty':[np.nan]})
    def scenario_weather(s,o,H,kind):
        W=s.B.W.iloc[:o+1]; idx=pd.date_range(W.index[-1]+pd.Timedelta(days=1),periods=H); rows=[]
        for d in idx:
            m=W[(abs(W.index.dayofyear-d.dayofyear)<=3)&(W.index.year<d.year)]; rows.append((m if len(m)>0 else W.tail(30)).mean())
        F=pd.DataFrame(rows,index=idx)
        if kind.startswith('Hot'): F[['temp_avg','temp_max','temp_min','feels_like']]+=3; F['humidity']-=5; F['precip']*=0.3
        if kind.startswith('Rainy'): F['precip']=np.maximum(F.precip,25); F['humidity']=np.minimum(F.humidity+15,98); F['cloud']=np.maximum(F.cloud,80); F['sun_hours']=np.minimum(F.sun_hours,3)
        if kind.startswith('Dry'): F['precip']=0; F['humidity']=np.maximum(F.humidity-10,20); F['cloud']=np.minimum(F.cloud,10); F['sun_hours']=np.maximum(F.sun_hours,11)
        return pd.concat([W,F[W.columns]])
    def _best_ml_price(s,hm):
        """Best ML price model for horizon bucket hm = lowest validation MAE among pred_* columns (bl_* baselines excluded)."""
        key=f'bestml{hm}'
        if key not in s.cache:
            T=pd.read_pickle(O+f'price_predictions_h{hm}.pkl'); v=T[T.split=='validation']
            c={k:np.abs(v[k]-v.y_mrp).mean() for k in T.columns if k.startswith('pred_')}
            s.cache[key]=min(c,key=c.get)[5:].split(' ')[0].replace('-','_')   # 'HistGB (tuned)' -> 'HistGB'
        return s.cache[key]
    def forecast_actual(s,store,item,origin=None,horizon=14,price_mult=1.0,weather=WEATHER_SCENARIOS[0],price_model='best_ml',demand_model='HistGB'):
        B=s.B; sid=s.sid(store,item); o=B.T-1 if origin is None else int((pd.Timestamp(origin)-B.dates[0]).days)
        assert 0<=o<=B.T-1, 'origin must lie inside the data'; scen=not weather.startswith('Strict'); rows=[]
        B.Wext=s.scenario_weather(o,horizon,weather) if scen else None
        try:
            for k in range(1,horizon+1):
                fr=s.frame(sid,o,k); hm=bucket(k)
                Xp=B.build(k,'nonlinear',planned_price=False,target=fr)
                last=Xp.mrp_last.iloc[0]; base=last if not np.isnan(last) else s.item_mean.get(item,s.item_mean.mean())
                if price_model=='Naive':   # baseline, only if explicitly requested
                    mrp=float(base); w=s.naive_q()[str(hm)]*base; used='Naive'
                else:                      # default 'best_ml', or an explicit name: HistGB / RandomForest / Ridge_ARX
                    used=s._best_ml_price(hm) if price_model=='best_ml' else price_model
                    pm=s.model(f'price_{used}_h{hm}'); mrp=float(base*np.exp(pm['model'].predict(Xp[pm['features']])[0])); w=pm['conformal_q90_rel']*base
                mrp_s=mrp*price_mult
                Xd=B.build(k,'nonlinear','target' if scen else 'origin',planned_price=True,target=fr); Xd['mrp_target']=mrp_s; Xd['mrp_target_vs_last']=mrp_s/Xd.mrp_last-1
                dm=s.model(f'demand_HistGB_plannedprice_tw_h{hm}' if scen else f'demand_HistGB_plannedprice_h{hm}')
                dpred=float(max(dm['model'].predict(Xd[dm['features']])[0],0)); lo,hi=interval(np.array([dpred]),dm['conformal_q90']); ma28=Xd.sold_ma28.iloc[0]
                rows.append(dict(Date=fr.Date.iloc[0],Store=store,Item=item,Horizon_day=k,Last_observed_MRP=last,Predicted_MRP=mrp,Scenario_MRP=mrp_s,Lower_Price_Bound=mrp-w,Upper_Price_Bound=mrp+w,
                    Predicted_Demand=dpred,Lower_Demand_Bound=float(lo[0]),Upper_Demand_Bound=float(hi[0]),Expected_Revenue=mrp_s*dpred,Weather_Scenario=weather,Price_Scenario=f'{(price_mult-1)*100:+.0f}% vs predicted MRP',
                    Expected_Price_Change_pct=(mrp_s/last-1)*100 if last==last else np.nan,Trailing_28d_avg_sold_at_origin=ma28,Expected_Demand_Change_pct=(dpred/ma28-1)*100 if ma28==ma28 and ma28>0 else np.nan,Price_Model_Used=used))
        finally: B.Wext=None
        F=pd.DataFrame(rows); F['Price_Trend']=np.where(F.Expected_Price_Change_pct>2,'Up',np.where(F.Expected_Price_Change_pct<-2,'Down','Flat')); return F

# ======================= PRICE REPRESENTATION SUPPORT (Mode B: positive adjusted detrended price) =======================
import warnings
from price_representation import PriceRep, apply_frozen, PRICE_DT_HIST, TREND_FEATS
STRICT=WEATHER_SCENARIOS[0]
def _rep(s):
    if 'rep' not in s.cache:
        cfg=json.load(open(O+'price_trend_config.json')); s.cache['rep']=apply_frozen(s.B,cfg['method'])   # FROZEN training-only constants
    return s.cache['rep']
def _dt_choice(s,hm):
    """Best ML detrended-price model for horizon bucket hm (validation MAE). Baselines (bl_*) are excluded."""
    key=f'dtchoice{hm}'
    if key not in s.cache:
        T=pd.read_pickle(O+f'price_dt_predictions_h{hm}.pkl'); v=T[(T.split=='validation')&T.evaluable]
        cands={c:np.abs(v[c]-v.y_mrp).mean() for c in T.columns if c.startswith('pred_')}; c=min(cands,key=cands.get)
        q=None; s.cache[key]=(c,q)
    return s.cache[key]
def forecast_dt(s,store,item,origin=None,horizon=14,price_mult=1.0):
    """Mode B. Price model forecasts P (positive adjusted detrended price); demand model B1 receives P (+ separate trend features);
    reconstruction: Detrended_hat=P_hat-c ; MRP_hat=TrendForecast+Detrended_hat. Scenarios multiply P (as specified) and are reconstructed to actual price BEFORE revenue.
    Weather: strict (origin) weather only; weather scenarios are not available in this mode."""
    B=s.B; rep=s._rep(); sid=s.sid(store,item); o=B.T-1 if origin is None else int((pd.Timestamp(origin)-B.dates[0]).days); assert 0<=o<=B.T-1; rows=[]; B.Wext=None
    for k in range(1,horizon+1):
        fr=s.frame(sid,o,k); hm=bucket(k); Xp=B.build(k,'nonlinear',planned_price=False,target=fr); rep.add_features(Xp,k)
        last,pl,tfc,c=Xp.mrp_last.iloc[0],Xp.p_last.iloc[0],Xp.trend_fc.iloc[0],Xp.adj_const.iloc[0]; base=dict(Date=fr.Date.iloc[0],Store=store,Item=item,Horizon_day=k,Price_Mode='Positive Adjusted Detrended Price',Weather_Scenario=STRICT+' [only mode available here]')
        if np.isnan(pl): rows.append(dict(base,Flag='NO_PRICE_HISTORY_AT_ORIGIN (cold start): no trend/detrended price available')); continue
        choice,q=s._dt_choice(hm)
        nm=choice[5:]; pm=s.model(f"price_dt_{nm.split(' ')[0].replace('-','_')}_h{hm}"); Phat=float(pl+pm['model'].predict(Xp[pm['features']])[0]); w=pm['conformal_q90_rel_trend']*max(float(Xp.trend_level.iloc[0]),1.0)
        Pscen=Phat*price_mult; rec=float(tfc+Phat-c); rec_s=float(tfc+Pscen-c)
        Xd=Xp.copy(); Xd['p_target']=Pscen; Xd['p_target_vs_last']=Pscen-pl; dm=s.model(f'demand_dt_B1_h{hm}'); dpred=float(max(dm['model'].predict(Xd[dm['features']])[0],0)); lo,hi=interval(np.array([dpred]),dm['conformal_q90']) if 'conformal_q90' in dm else (np.array([np.nan]),np.array([np.nan]))
        ma28=Xp.sold_ma28.iloc[0]; flag=[]
        if Phat<=0: flag.append('PREDICTED_P_NONPOSITIVE')
        if rec<=0 or rec_s<=0: flag.append('RECONSTRUCTED_ACTUAL_PRICE_NONPOSITIVE (investigate; not replaced)')
        rows.append(dict(base,Last_observed_MRP=last,Estimated_Trend_Forecast=float(tfc),Adjustment_Constant=float(c),Predicted_P=Phat,Scenario_P=Pscen,Predicted_Raw_Detrended=Phat-c,Reconstructed_Predicted_MRP=rec,Predicted_MRP=rec,Scenario_MRP=rec_s,
            Lower_Price_Bound=rec-w,Upper_Price_Bound=rec+w,Predicted_Demand=dpred,Lower_Demand_Bound=float(lo[0]),Upper_Demand_Bound=float(hi[0]),Expected_Revenue=rec_s*dpred,Price_Scenario=f'{(price_mult-1)*100:+.0f}% applied to P (not to MRP)',
            Expected_Price_Change_pct=(rec_s/last-1)*100 if last==last else np.nan,Trailing_28d_avg_sold_at_origin=ma28,Expected_Demand_Change_pct=(dpred/ma28-1)*100 if ma28==ma28 and ma28>0 else np.nan,Price_Model_Used=choice,Flag='; '.join(flag)))
    F=pd.DataFrame(rows); 
    if 'Expected_Price_Change_pct' in F: F['Price_Trend']=np.where(F.Expected_Price_Change_pct>2,'Up',np.where(F.Expected_Price_Change_pct<-2,'Down','Flat'))
    return F
def forecast(s,store,item,origin=None,horizon=14,price_mult=1.0,weather=WEATHER_SCENARIOS[0],price_model='best_ml',demand_model='HistGB',price_mode='actual'):
    """price_mode: 'actual' | 'detrended' | 'both' (side by side, stacked with a Price_Mode column)"""
    if price_mode=='actual': F=s.forecast_actual(store,item,origin,horizon,price_mult,weather,price_model,demand_model); F['Price_Mode']='Actual Price'; return F
    if price_mode=='detrended': return s.forecast_dt(store,item,origin,horizon,price_mult)
    a=s.forecast_actual(store,item,origin,horizon,price_mult,weather,price_model,demand_model); a['Price_Mode']='Actual Price'; return pd.concat([a,s.forecast_dt(store,item,origin,horizon,price_mult)],ignore_index=True)
Forecaster._rep=_rep; Forecaster._dt_choice=_dt_choice; Forecaster.forecast_dt=forecast_dt; Forecaster.forecast=forecast

def integrated_backtest():
    """Test-period evaluation of the integrated flow: demand model fed PREDICTED MRP (from the price model) vs ACTUAL MRP."""
    B=Base(); out=[]
    for h in [1,7,14,30]:
        X=B.build(h,'nonlinear',planned_price=True); tr,va,te=split_masks(X); ok=(X.y_sold>=0).values; m=te&ok
        PT=pd.read_pickle(O+f'price_predictions_h{h}.pkl'); PT=PT[PT.split=='test'].set_index(['date','series_id'])
        key=pd.MultiIndex.from_arrays([X.loc[m,'date'],X.loc[m,'series_id']]); pps={'NAIVE (selected) MRP':PT['bl_Naive (last observed MRP)'].reindex(key).values,'HistGB-predicted MRP':PT['pred_HistGB (tuned)'].reindex(key).values}
        dm=joblib.load(O+f'models/demand_HistGB_plannedprice_h{h}.joblib'); f=dm['features']; y=X.loc[m,'y_sold'].values; mrp=X.loc[m,'y_mrp'].values
        a=np.maximum(dm['model'].predict(X.loc[m,f]),0); flows=[('Demand with ACTUAL MRP as planned price (oracle)',a,mrp)]
        for pn,pp in pps.items():
            X2=X.loc[m].copy(); X2['mrp_target']=pp; X2['mrp_target_vs_last']=pp/X2.mrp_last-1; flows.append((f'Integrated: demand fed {pn}',np.maximum(dm['model'].predict(X2[f]),0),pp))
        for nm,p,pr in flows:
            out.append(dict(horizon=h,flow=nm,**{k:v for k,v in metrics(y,p).items()},revenue_actual=float((y*mrp).sum()),revenue_pred=float((p*pr).sum()),revenue_WAPE=float(np.abs(p*pr-y*mrp).sum()/(y*mrp).sum()*100),revenue_bias_pct=float((p*pr-y*mrp).sum()/(y*mrp).sum()*100)))
    R=pd.DataFrame(out); R.to_csv(O+'integrated_backtest.csv',index=False); print(R.round(3).to_string(index=False)); return R
def train_scenario_models():
    """Target-weather + planned-price demand models, used ONLY for labelled weather-scenario forecasts."""
    import json; best=json.load(open(O+'best_params_demand.json')); B=Base()
    for h in [1,7,14,30]:
        X=B.build(h,'nonlinear','target',planned_price=True); tr,va,te=split_masks(X); ok=(X.y_sold>=0).values; f=demand_features(X,'nonlinear',True); y=X.y_sold.values
        m1=make_hgb('poisson',**best['hgb']).fit(X.loc[tr&ok,f],y[tr&ok]); q=conformal_scale(y[va&ok],np.maximum(m1.predict(X.loc[va&ok,f]),0))
        m2=make_hgb('poisson',**best['hgb']).fit(X.loc[(tr|va)&ok,f],y[(tr|va)&ok]); joblib.dump(dict(model=m2,features=f,horizon=h,conformal_q90=q,note='target-date weather = scenario assumption'),O+f'models/demand_HistGB_plannedprice_tw_h{h}.joblib',compress=3); print('scenario model',h,flush=True)
if __name__=='__main__':
    import sys
    if 'train' in sys.argv: train_scenario_models()
    if 'backtest' in sys.argv: integrated_backtest()
