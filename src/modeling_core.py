"""Shared modelling utilities: feature sets, model factories, metrics, baselines (incl. Croston/SBA), conformal intervals."""
import numpy as np, pandas as pd, time, warnings
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from feature_engineering import *
warnings.filterwarnings('ignore')
CAL=['dow','dom','woy','month','quarter','is_weekend','season']; IDS=['store_code','item_code','cat_code']
HIST_D=['sold_o0','sold_o1','sold_o2','sold_o6','sold_o13','sold_o27','sold_ma3','sold_ma7','sold_ma14','sold_ma28','sold_std7','sold_std28','sold_min14','sold_max14','sold_same_dow','sold_expanding_mean','obs_rate28','days_since_record','series_age']
HIST_S=['supply_o0','supply_o2','supply_o6','supply_o13','supply_ma7','supply_ma14','supply_ma28']
HIST_P=['mrp_last','mrp_lag7','mrp_lag14','mrp_lag28','mrp_ma7','mrp_ma28','mrp_std28','mrp_pct7','mrp_pct28','mrp_same_dow']
def wcols(X,level):
    cur=[c for c in X.columns if c.startswith('w_') and not any(k in c for k in ['_lag','_ma','_cum','_std7','_sq','_x_','_flag'])]
    shifted=[c for c in X.columns if c.startswith('w_') and any(k in c for k in ['_lag','_ma','_cum','_std7']) and '_flag' not in c]
    nonlin=[c for c in X.columns if c.startswith('w_') and any(k in c for k in ['_sq','_x_','_flag'])]
    return {'none':[], 'current':cur,'shifted':cur+shifted,'nonlinear':cur+shifted+nonlin}[level]
def demand_features(X,level='nonlinear',planned_price=False):
    f=CAL+IDS+HIST_D+HIST_S+HIST_P+wcols(X,level)
    if planned_price: f+=['mrp_target','mrp_target_vs_last']
    return f
def price_features(X,level='nonlinear'): return CAL+IDS+HIST_D+HIST_S+HIST_P+wcols(X,level)
# ---------------- metrics ----------------
def metrics(y,p,mape=False,hi_thr=None):
    y=np.asarray(y,float); p=np.asarray(p,float); e=p-y; m=dict(n=len(y),MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),WAPE=np.abs(e).sum()/max(np.abs(y).sum(),1e-9)*100,Bias_pct=e.sum()/max(np.abs(y).sum(),1e-9)*100)
    if mape: nz=y!=0; m['MAPE']=(np.abs(e[nz])/np.abs(y[nz])).mean()*100
    if hi_thr is not None:
        z=y==0; m['MAE_zero_demand']=np.abs(e[z]).mean() if z.any() else np.nan; m['share_zero_pred_lt0.5']=(p[z]<0.5).mean() if z.any() else np.nan
        h=y>=hi_thr; m['WAPE_high_demand']=np.abs(e[h]).sum()/max(np.abs(y[h]).sum(),1e-9)*100 if h.any() else np.nan
    return m
# ---------------- models ----------------
def make_rf(**kw): 
    p=dict(n_estimators=60,max_depth=14,min_samples_leaf=10,max_features=0.33,max_samples=0.3,n_jobs=1,random_state=0); p.update(kw); return RandomForestRegressor(**p)
def make_hgb(loss='squared_error',**kw):
    p=dict(loss=loss,max_iter=250,learning_rate=0.06,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=1.0,max_features=0.7,categorical_features=['store_code','item_code','cat_code'],early_stopping=False,random_state=0); p.update(kw); return HistGradientBoostingRegressor(**p)
def make_ridge(alpha=30.0): return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),Ridge(alpha=alpha))
# ---------------- Croston / SBA ----------------
def croston_states(B,alpha=0.1,sba=True):
    """online Croston/SBA forecast state at each day (uses only data up to and including that day). missing records are skipped (not zeros)."""
    S,T=B.sold.shape; F=np.full((S,T),np.nan,np.float32)
    for i in range(S):
        z=p=None; q=1
        for t in range(T):
            v=B.sold[i,t]
            if not np.isnan(v):
                if z is None: 
                    if v>0: z=v; p=1.0; q=1
                    else: q+=1
                else:
                    if v>0: z=z+alpha*(v-z); p=p+alpha*(q-p); q=1
                    else: q+=1
            if z is not None: F[i,t]=(z/p)*((1-alpha/2) if sba else 1.0)
    return F
def baselines(B,X,h,sba_states=None):
    t=(pd.to_datetime(X.date)-B.dates[0]).dt.days.values; o=t-h; rows=X.series_id.values; g=np.nanmean(B.sold[:, :730])
    exp=X.sold_expanding_mean.fillna(g).values
    out={'Historical average (expanding)':exp,
         'Seasonal naive (same weekday)':X.sold_same_dow.fillna(X.sold_ma28).fillna(pd.Series(exp)).values,
         'Moving average 7d':X.sold_ma7.fillna(X.sold_ma28).fillna(pd.Series(exp)).values,
         'Moving average 28d':X.sold_ma28.fillna(pd.Series(exp)).values}
    if sba_states is not None: out['Croston-SBA']=pd.Series(B.at(sba_states,rows,o)).fillna(pd.Series(exp)).values
    return out
# ---------------- conformal ----------------
def conformal_scale(val_y,val_p,alpha=0.1,scale_fn=lambda p:np.sqrt(np.maximum(p,0)+1)):
    r=np.abs(val_y-val_p)/scale_fn(val_p); return float(np.quantile(r,1-alpha))
def interval(p,q,lo_clip=0.0,scale_fn=lambda p:np.sqrt(np.maximum(p,0)+1)):
    w=q*scale_fn(p); lo=p-w; hi=p+w
    return (np.maximum(lo,lo_clip) if lo_clip is not None else lo),hi
if __name__=='__main__':
    B=Base(); X=B.build(1,'nonlinear'); tr,va,te=split_masks(X); ok=(X.y_sold>=0).values
    f=demand_features(X,'nonlinear'); print(len(f),'features')
    for nm,m in [('HGB poisson',make_hgb('poisson')),('RF',make_rf()),('Ridge',make_ridge())]:
        t0=time.time(); m.fit(X.loc[tr&ok,f],X.loc[tr&ok,'y_sold']); p=m.predict(X.loc[va&ok,f]); print(nm,round(time.time()-t0,1),'s',metrics(X.loc[va&ok,'y_sold'],p))
