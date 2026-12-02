"""Phase 6: leakage-safe feature engineering. Direct multi-horizon design:
for a TARGET row (series s, date t) and horizon h, every history feature is computed at ORIGIN o=t-h or earlier.
Weather modes: 'origin' (strict; only weather observed up to o)  |  'target' (weather at/before t treated as a perfect forecast = scenario/upper-bound variant).
Missing records are NaN (never silently zero)."""
import numpy as np, pandas as pd, json
from config import O
SPLIT=dict(train_end='2025-12-31',val_start='2026-01-01',val_end='2026-04-30',test_start='2026-05-01')
CORE=['temp_avg','temp_max','temp_min','humidity','precip','cloud','sun_hours','wind','pressure']
LAGS=[1,2,3,7,14]; ROLL=[3,7,14]
HOT_T=27.5; HEAVY_RAIN=20.0   # thresholds from nonlinear_weather.py (temp stump at 27.5 C overall, no-month spec; NOT significant after adjustment)
SEASON={12:0,1:0,2:0,3:1,4:1,5:1,6:2,7:2,8:2,9:2,10:3,11:3}

class Base:
    def __init__(s):
        df=pd.read_pickle(O+'clean.pkl'); s.W=pd.read_pickle(O+'weather_daily.pkl'); s.dates=s.W.index; s.T=len(s.dates)
        s.series=sorted(df.series.unique()); s.sidx={k:i for i,k in enumerate(s.series)}; S=len(s.series)
        df['si']=df.series.map(s.sidx); df['ti']=(df.Date-s.dates[0]).dt.days
        s.df=df
        def mat(col,neg_nan=False):
            M=np.full((S,s.T),np.nan,np.float32); v=df[col].values.astype(np.float32)
            if neg_nan: v=np.where(v<0,np.nan,v)
            M[df.si.values,df.ti.values]=v; return M
        s.sold=mat('Sold Qty',True); s.supply=mat('Supply Qty'); s.mrp=mat('MRP')
        s.obs=~np.isnan(mat('MRP'))
        s.mrp_ff=pd.DataFrame(s.mrp.T).ffill().values.T.astype(np.float32)   # last observed MRP carried forward (at or before day)
        # days since last record
        last=np.where(s.obs,np.arange(s.T)[None,:],-1); last=np.maximum.accumulate(last,axis=1); s.days_since=(np.arange(s.T)[None,:]-last).astype(np.float32); s.days_since[last<0]=np.nan
        first=np.array([np.argmax(s.obs[i]) for i in range(S)]); s.first_obs=first
        s.store_code=pd.factorize(df.drop_duplicates('series').set_index('series').loc[s.series,'Store'])[0]
        meta=df.drop_duplicates('series').set_index('series').loc[s.series]
        s.store_code=pd.Categorical(meta.Store).codes; s.item_code=pd.Categorical(meta['Item Name']).codes; s.cat_code=pd.Categorical(meta.category).codes
        s.store_names=list(pd.Categorical(meta.Store).categories); s.item_names=list(pd.Categorical(meta['Item Name']).categories)
        # nan-aware cumulative stats for expanding mean
        z=np.nan_to_num(s.sold); s.cs=np.cumsum(z,1); s.cn=np.cumsum(~np.isnan(s.sold),1)
        s.cs_m=np.cumsum(np.nan_to_num(s.mrp),1); s.cn_m=np.cumsum(s.obs,1)
    def at(s,M,rows,t):   # value M[rows, t] with NaN for t<0 or t>=T
        t=np.asarray(t); ok=(t>=0)&(t<s.T); out=np.full(len(rows),np.nan,np.float32); out[ok]=M[rows[ok],t[ok]]; return out
    def roll(s,M,rows,o,w,fn='mean'):
        """nan-aware window [o-w+1, o] statistic computed per row"""
        idx=o[:,None]-np.arange(w)[None,:]; valid=(idx>=0)&(idx<s.T); idx=np.clip(idx,0,s.T-1)
        X=M[rows[:,None],idx]; X=np.where(valid,X,np.nan)
        with np.errstate(all='ignore'):
            import warnings; warnings.simplefilter('ignore')
            return {'mean':np.nanmean,'std':np.nanstd,'min':np.nanmin,'max':np.nanmax}[fn](X,axis=1).astype(np.float32)
    def wfeat(s,ref,level):
        """weather features at reference day index ref (array). level: 'none'|'current'|'shifted'|'nonlinear'"""
        F={}
        if level=='none': return F
        WW=getattr(s,'Wext',None); WW=s.W if WW is None else WW; TW=len(WW)
        Wv={v:WW[v].values.astype(np.float32) for v in CORE}
        def g(v,t): 
            t=np.asarray(t); ok=(t>=0)&(t<TW); out=np.full(len(t),np.nan,np.float32); out[ok]=Wv[v][t[ok]]; return out
        for v in CORE: F[f'w_{v}']=g(v,ref)
        F['w_temp_range']=F['w_temp_max']-F['w_temp_min']
        if level in('shifted','nonlinear'):
            for v in CORE:
                for L in LAGS: F[f'w_{v}_lag{L}']=g(v,ref-L)
                for w in ROLL:
                    idx=ref[:,None]-np.arange(w)[None,:]; X=np.where(idx>=0,Wv[v][np.clip(idx,0,TW-1)],np.nan); F[f'w_{v}_ma{w}']=np.nanmean(X,1).astype(np.float32)
            for w in [3,7,14]:
                idx=ref[:,None]-np.arange(w)[None,:]; X=np.where(idx>=0,Wv['precip'][np.clip(idx,0,TW-1)],np.nan); F[f'w_precip_cum{w}']=np.nansum(np.where(np.isnan(X),0,X),1).astype(np.float32)
            for v,nm in [('temp_avg','temp_std7'),('humidity','hum_std7')]:
                idx=ref[:,None]-np.arange(7)[None,:]; X=np.where(idx>=0,Wv[v][np.clip(idx,0,TW-1)],np.nan); F['w_'+nm]=np.nanstd(X,1).astype(np.float32)
        if level=='nonlinear':
            T_=F['w_temp_avg']; H_=F['w_humidity']; P_=F['w_precip']
            F['w_temp_sq']=T_**2; F['w_hum_sq']=H_**2; F['w_temp_x_hum']=T_*H_
            F['w_hot_flag']=(T_>=HOT_T).astype(np.float32); F['w_rain_flag']=(P_>0.5).astype(np.float32); F['w_heavy_rain_flag']=(P_>=HEAVY_RAIN).astype(np.float32)
            F['w_precip_cum7_flag']=(F['w_precip_cum7']>=10.75).astype(np.float32)
        return F
    def build(s,h,weather='none',weather_mode='origin',planned_price=False,target=None):
        df=s.df if target is None else target; rows=df.si.values; t=df.ti.values; o=t-h
        X=pd.DataFrame({'date':df.Date.values,'store':df.Store.values,'item':df['Item Name'].values,'series_id':rows,'y_sold':df['Sold Qty'].values.astype(np.float32),'y_mrp':df.MRP.values.astype(np.float32),'y_supply':df['Supply Qty'].values.astype(np.float32)})
        X['h']=h
        # calendar (target date)
        dt=df.Date
        X['dow']=dt.dt.dayofweek.values; X['dom']=dt.dt.day.values; X['woy']=dt.dt.isocalendar().week.values.astype(int); X['month']=dt.dt.month.values; X['quarter']=dt.dt.quarter.values
        X['is_weekend']=(X.dow>=5).astype(int); X['season']=X.month.map(SEASON)
        # ids
        X['store_code']=s.store_code[rows]; X['item_code']=s.item_code[rows]; X['cat_code']=s.cat_code[rows]
        # demand history at origin
        for k in [0,1,2,6,13,27]: X[f'sold_o{k}']=s.at(s.sold,rows,o-k)
        for w in [3,7,14,28]: X[f'sold_ma{w}']=s.roll(s.sold,rows,o,w,'mean')
        X['sold_std7']=s.roll(s.sold,rows,o,7,'std'); X['sold_std28']=s.roll(s.sold,rows,o,28,'std'); X['sold_min14']=s.roll(s.sold,rows,o,14,'min'); X['sold_max14']=s.roll(s.sold,rows,o,14,'max')
        k=int(np.ceil(h/7)); X['sold_same_dow']=s.at(s.sold,rows,t-7*k)   # most recent same weekday available at origin
        oc=np.clip(o,0,s.T-1); n=s.cn[rows,oc]; X['sold_expanding_mean']=np.where((o>=0)&(n>0),s.cs[rows,oc]/np.maximum(n,1),np.nan).astype(np.float32)
        X['obs_rate28']=s.roll(s.obs.astype(np.float32),rows,o,28,'mean'); X['days_since_record']=s.at(s.days_since,rows,o)
        X['series_age']=np.where(o>=0,o-s.first_obs[rows],np.nan).astype(np.float32)
        # supply history at origin
        for k_ in [0,2,6,13]: X[f'supply_o{k_}']=s.at(s.supply,rows,o-k_)
        for w in [7,14,28]: X[f'supply_ma{w}']=s.roll(s.supply,rows,o,w,'mean')
        # price history at origin (last observed value carried forward)
        X['mrp_last']=s.at(s.mrp_ff,rows,o)
        for k_ in [7,14,28]: X[f'mrp_lag{k_}']=s.at(s.mrp_ff,rows,o-k_)
        for w in [7,28]: X[f'mrp_ma{w}']=s.roll(s.mrp_ff,rows,o,w,'mean')
        X['mrp_std28']=s.roll(s.mrp_ff,rows,o,28,'std'); X['mrp_pct7']=(X.mrp_last/X.mrp_lag7-1).astype(np.float32); X['mrp_pct28']=(X.mrp_last/X.mrp_lag28-1).astype(np.float32)
        X['mrp_same_dow']=s.at(s.mrp_ff,rows,t-7*k)
        if planned_price: X['mrp_target']=X['y_mrp']; X['mrp_target_vs_last']=(X.mrp_target/X.mrp_last-1).astype(np.float32)
        # weather
        ref=(t if weather_mode=='target' else o); 
        for kk,v in s.wfeat(ref,weather).items(): X[kk]=v
        return X
def split_masks(X):
    d=pd.to_datetime(X.date); tr=d<=SPLIT['train_end']; va=(d>=SPLIT['val_start'])&(d<=SPLIT['val_end']); te=d>=SPLIT['test_start']; return tr.values,va.values,te.values
def meta_cols(X): return ['date','store','item','series_id','y_sold','y_mrp','y_supply','h']
if __name__=='__main__':
    import time; t0=time.time(); B=Base(); print('base',round(time.time()-t0,1),'s')
    for h in [1,7]:
        X=B.build(h,'nonlinear'); tr,va,te=split_masks(X); print(h,X.shape,'train/val/test rows',tr.sum(),va.sum(),te.sum(),round(time.time()-t0,1),'s')
    # LEAKAGE UNIT TESTS: perturb the future and verify features at origin do not change
    X1=B.build(7,'nonlinear'); import copy
    B2=copy.copy(B); B2.sold=B.sold.copy(); B2.sold[:,600:]=999; B2.mrp_ff=B.mrp_ff.copy(); B2.mrp_ff[:,600:]=999; B2.W=B.W.copy(); B2.W.iloc[600:]=999
    B2.cs=np.cumsum(np.nan_to_num(B2.sold),1); B2.cn=B.cn
    X2=B2.build(7,'nonlinear'); target_before=(X1.date<B.dates[600+7]).values
    feat=[c for c in X1.columns if c not in meta_cols(X1)+['mrp_target']]
    diff=[c for c in feat if not np.allclose(X1.loc[target_before,c].values.astype(float),X2.loc[target_before,c].values.astype(float),equal_nan=True)]
    print('LEAK TEST (features of targets before day 607 unchanged when days>=600 are corrupted); leaking columns:',diff)
