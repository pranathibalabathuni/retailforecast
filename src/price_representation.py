"""ADDITIONAL REQUIREMENT: two price representations.
  Mode A  Actual price            : MRP (rupees)
  Mode B  Positive adjusted detrended price :  P = (MRP - TrendForecast) + c_s ,   c_s = max(0, eps - min_train(raw detrended))   (training data only)
Reconstruction (always available):  Detrended_hat = P_hat - c_s ;  MRP_hat = TrendForecast + Detrended_hat.
LEAKAGE CONTROL: the trend used anywhere is CAUSAL -- level/slope at day u are estimated only from prices observed on or before u.
For a forecast made at origin o for horizon k the trend is extrapolated as  TF = L_o + slope_o * phi(k)  (phi(k)=k for linear/mean (slope 0), damped sum for Holt).
Raw detrended target   D*_{t|o} = MRP_t - TF_{t|o}   (trend FORECAST made at the origin, never the future price).
Adjustment constants are computed per store-item series from TRAINING rows only (history D_u and targets D*_{t|o}, all horizons) and then frozen:
 series with no training data fall back to the item-level then global training minimum (documented in price_adjustment_constants.csv).
Validation / test / forecast data are never shifted independently; any P<=0 there is FLAGGED, not clipped.
STL decomposition is not used: statsmodels was not used, and a two-sided STL would use future prices at the forecast origin."""
import numpy as np, pandas as pd, json, warnings
from feature_engineering import Base, SPLIT
from config import O
warnings.filterwarnings('ignore')
EPS=0.01; HZ=[1,7,14,30]
METHODS={'rolling_mean_90':dict(kind='mean',w=90),'linear_90':dict(kind='linear',w=90),'linear_180':dict(kind='linear',w=180),'holt_damped':dict(kind='holt',alpha=0.15,beta=0.03,phi=0.92)}
def compute_trend(B,spec):
    Y=B.mrp_ff.astype(np.float64); S,T=Y.shape; valid=~np.isnan(Y); y0=np.nan_to_num(Y)
    if spec['kind'] in('mean','linear'):
        w=spec['w']; x=np.tile(np.arange(T,dtype=np.float64),(S,1))
        def win(A): c=np.cumsum(A,1); out=c.copy(); out[:,w:]=c[:,w:]-c[:,:-w]; return out
        n=win(valid.astype(float)); Sx=win(x*valid); Sy=win(y0); Sxx=win(x*x*valid); Sxy=win(x*y0)
        with np.errstate(all='ignore'):
            xb=Sx/n; yb=Sy/n; varx=Sxx/n-xb**2; cov=Sxy/n-xb*yb
            slope=np.where((spec['kind']=='linear')&(n>=14)&(varx>1e-6),cov/varx,0.0); level=yb+slope*(x-xb)
        level[n<1]=np.nan; slope[n<1]=np.nan; return level,slope
    a,b_,ph=spec['alpha'],spec['beta'],spec['phi']; L=np.full((S,T),np.nan); Bt=np.full((S,T),np.nan); l=np.full(S,np.nan); b=np.zeros(S); init=np.zeros(S,bool)
    for u in range(T):
        ob=B.obs[:,u]; y=Y[:,u]; new=ob&~init; l[new]=y[new]; b[new]=0.0; init|=new
        upd=ob&~new&init; lp=l.copy(); l[upd]=a*y[upd]+(1-a)*(lp[upd]+ph*b[upd]); b[upd]=b_*(l[upd]-lp[upd])+(1-b_)*ph*b[upd]
        L[:,u]=np.where(init,l,np.nan); Bt[:,u]=np.where(init,b,np.nan)
    return L,Bt
class PriceRep:
    def __init__(s,B,method,constants=None):
        s.B=B; s.method=method; s.spec=METHODS[method]; s.L,s.slope=compute_trend(B,s.spec); s.D=B.mrp_ff.astype(np.float64)-s.L
        s.c,s.c_source,s.c_trainmin=(constants if constants is not None else s.constants())
    def phi(s,k):
        if s.spec['kind']=='holt': p=s.spec['phi']; return p*(1-p**k)/(1-p)
        return float(k)
    def constants(s):
        B=s.B; te=(pd.Timestamp(SPLIT['train_end'])-B.dates[0]).days; mins=np.nanmin(np.where(np.isnan(s.D[:,:te+1]),np.inf,s.D[:,:te+1]),axis=1)
        for h in HZ:
            tf=s.L[:,:te+1-h]+s.slope[:,:te+1-h]*s.phi(h); Dt=B.mrp[:,h:te+1]-tf; m2=np.min(np.where(np.isnan(Dt),np.inf,Dt),axis=1); mins=np.minimum(mins,m2)
        mins=np.where(np.isinf(mins),np.nan,mins); S=len(mins); src=np.array(['series']*S,dtype=object)
        items=B.item_code; im={i:np.nanmin(mins[items==i]) if np.isfinite(mins[items==i]).any() else np.nan for i in np.unique(items)}; gmin=np.nanmin(mins)
        for i in range(S):
            if not np.isfinite(mins[i]):
                if np.isfinite(im[items[i]]): mins[i]=im[items[i]]; src[i]='item-level training minimum'
                else: mins[i]=gmin; src[i]='global training minimum'
        return np.maximum(0.0,EPS-mins),src,mins
    def tf(s,rows,o,k): return s.B.at(s.L,rows,o)+s.B.at(s.slope,rows,o)*s.phi(k)
    def add_features(s,X,h):
        """adds detrended-price history features, separate trend features, trend forecast and the positive-adjusted target. Everything uses days <= origin o=t-h."""
        B=s.B; rows=X.series_id.values; t=(pd.to_datetime(X.date)-B.dates[0]).dt.days.values; o=t-h; c=s.c[rows]
        X['p_last']=B.at(s.D,rows,o)+c
        for k in [7,14,28]: X[f'p_lag{k}']=B.at(s.D,rows,o-k)+c
        X['p_ma7']=B.roll(s.D,rows,o,7,'mean')+c; X['p_ma28']=B.roll(s.D,rows,o,28,'mean')+c; X['p_std28']=B.roll(s.D,rows,o,28,'std')
        X['p_diff7']=X.p_last-X.p_lag7; X['p_diff28']=X.p_last-X.p_lag28; X['p_same_dow']=B.at(s.D,rows,t-7*int(np.ceil(h/7)))+c
        Lo=B.at(s.L,rows,o); X['trend_level']=Lo; X['trend_slope']=B.at(s.slope,rows,o); X['trend_fc']=s.tf(rows,o,h); X['trend_fc_vs_level']=X.trend_fc/Lo-1; X['trend_chg28']=Lo/B.at(s.L,rows,o-28)-1
        X['adj_const']=c; X['y_P']=X.y_mrp-X.trend_fc+c; X['p_target']=X['y_P']; X['p_target_vs_last']=X.p_target-X.p_last
        return X
    def reconstruct(s,P_hat,X):
        """P_hat -> (raw detrended prediction, reconstructed actual MRP)"""
        d=np.asarray(P_hat)-X.adj_const.values; return d,X.trend_fc.values+d
PRICE_DT_HIST=['p_last','p_lag7','p_lag14','p_lag28','p_ma7','p_ma28','p_std28','p_diff7','p_diff28','p_same_dow']
TREND_FEATS=['trend_level','trend_slope','trend_fc','trend_fc_vs_level','trend_chg28']
def save_config(rep,selection=None):
    cfg=dict(method=rep.method,spec=rep.spec,epsilon=EPS,horizons=HZ,train_end=SPLIT['train_end'],note='trend is causal (info<=origin); constants per series from training rows only; frozen for val/test/forecast',selection=selection)
    json.dump(cfg,open(O+'price_trend_config.json','w'),indent=1)
    B=rep.B; rows=pd.DataFrame({'series':B.series,'Store':[s.split(' | ')[0] for s in B.series],'Item':[s.split(' | ',1)[1] for s in B.series],'adjustment_constant':rep.c,'constant_source':rep.c_source,'min_training_raw_detrended':rep.c_trainmin,'trend_method':rep.method,'epsilon':EPS})
    rows.to_csv(O+'price_adjustment_constants.csv',index=False)
def export_dataset(rep):
    """per observed row: Actual MRP, causal Estimated Trend (at that date), Raw Detrended Price, Adjustment Constant, Positive Adjusted Detrended Price (storage requirement)"""
    B=rep.B; df=B.df; r=df.si.values; t=df.ti.values; tr=(df.Date<=SPLIT['train_end'])
    out=pd.DataFrame({'Date':df.Date,'Store':df.Store,'Item':df['Item Name'],'Actual MRP':df.MRP,'Estimated Trend (causal, info<=date)':rep.L[r,t],'Trend slope per day':rep.slope[r,t]})
    out['Raw Detrended Price']=out['Actual MRP']-out['Estimated Trend (causal, info<=date)']; out['Adjustment Constant']=rep.c[r]; out['Positive Adjusted Detrended Price']=out['Raw Detrended Price']+out['Adjustment Constant']
    out['Split']=np.where(tr,'train',np.where(df.Date<=SPLIT['val_end'],'validation','test')); out['P_positive']=out['Positive Adjusted Detrended Price']>0
    out.to_csv(O+'price_representation_dataset.csv',index=False); return out
def transform_new_data(new_df,rep_cfg_path=None):
    """Apply the SAME frozen transformation to newly arrived daily rows (columns Date, Store, Item Name, MRP) appended to the history.
    Re-runs the causal trend on the extended history with the saved config and the saved (frozen) adjustment constants."""
    cfg=json.load(open(O+'price_trend_config.json')); consts=pd.read_csv(O+'price_adjustment_constants.csv').set_index('series')
    raise NotImplementedError('see README: append rows to the raw file, run data_cleaning.py then price_representation.py apply; constants are re-used from price_adjustment_constants.csv')
def apply_frozen(B,method):
    """rebuild PriceRep for an extended Base using the FROZEN constants (never recomputed)."""
    cs=pd.read_csv(O+'price_adjustment_constants.csv').set_index('series').loc[B.series]; return PriceRep(B,method,constants=(cs.adjustment_constant.values,cs.constant_source.values,cs.min_training_raw_detrended.values))
def select_trend_method(B,hs=(1,7,14)):
    """chronological validation: for each trend method fit the detrended HistGB pipeline on TRAIN rows and score reconstructed actual-price MAE on VALIDATION rows."""
    from modeling_core import make_hgb, price_features, wcols, CAL, IDS, HIST_D, HIST_S, split_masks
    import time; rows=[]; Xs={h:B.build(h,'nonlinear') for h in hs}; best=json.load(open(O+'best_params_price.json'))['hgb']
    for m in METHODS:
        rep=PriceRep(B,m)
        for h in hs:
            X=rep.add_features(Xs[h].copy(),h); tr,va,te=split_masks(X); f=CAL+IDS+HIST_D+HIST_S+PRICE_DT_HIST+TREND_FEATS+wcols(X,'nonlinear'); ok=X.y_P.notna().values&X.p_last.notna().values
            mod=make_hgb('squared_error',**best).fit(X.loc[tr&ok,f],(X.y_P-X.p_last)[tr&ok]); ph=X.p_last[va].values+mod.predict(X.loc[va,f]); _,rec=rep.reconstruct(ph,X.loc[va]); y=X.y_mrp[va].values
            persist=X.trend_fc[va].values+(X.p_last[va].values-X.adj_const[va].values); trendonly=X.trend_fc[va].values
            rows.append(dict(method=m,horizon=h,val_MAE_HistGB_reconstructed=np.nanmean(np.abs(rec-y)[ok[va]]),val_MAE_persistence_plus_trend=np.nanmean(np.abs(persist-y)),val_MAE_trend_only=np.nanmean(np.abs(trendonly-y)),n_nonpositive_P_val=int((X.y_P[va]<=0).sum()),train_P_min=float(X.y_P[tr&ok].min())))
        print('trend method',m,'done',flush=True)
    R=pd.DataFrame(rows); R.to_csv(O+'trend_method_selection.csv',index=False); g=R.groupby('method').val_MAE_HistGB_reconstructed.mean(); return g.idxmin(),R
if __name__=='__main__':
    B=Base(); m,R=select_trend_method(B); print(R.round(3).to_string(index=False)); print('selected',m)
    rep=PriceRep(B,m); save_config(rep,R.to_dict('records')); D=export_dataset(rep); print(D[D.Split=='train']['Positive Adjusted Detrended Price'].min(),'min P in training (must be >0)'); print(D.groupby('Split').P_positive.mean().round(4).to_dict())
