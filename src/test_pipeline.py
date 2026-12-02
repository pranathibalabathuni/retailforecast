"""Sanity / leakage tests. Run: python test_pipeline.py"""
import numpy as np, pandas as pd, copy, joblib, glob
from modeling_core import *
from config import O
def test_all():
    B=Base(); res={}
    # 1 chronological split, no overlap
    X=B.build(7,'nonlinear'); tr,va,te=split_masks(X); d=pd.to_datetime(X.date)
    assert d[tr].max()<d[va].min()<=d[va].max()<d[te].min(); assert not (tr&va).any() and not (va&te).any(); res['chronological_split']='ok'
    # 2 no availability / opening stock / closing columns in any feature list
    bad=[c for c in X.columns if 'vailab' in c or 'opening' in c.lower() or 'closing' in c.lower()]; assert not bad
    for p in glob.glob(O+'models/demand_*.joblib'):
        f=joblib.load(p)['features']; assert not [c for c in f if 'vailab' in c or 'closing' in c.lower() or c.startswith('y_')],p
    res['availability_not_used_in_demand_models']='ok'
    # 3 future-perturbation leakage test (sold, MRP and weather beyond day 600 corrupted)
    X1=B.build(7,'nonlinear'); B2=copy.copy(B); B2.sold=B.sold.copy(); B2.sold[:,600:]=999; B2.mrp_ff=B.mrp_ff.copy(); B2.mrp_ff[:,600:]=999; B2.supply=B.supply.copy(); B2.supply[:,600:]=999; B2.W=B.W.copy(); B2.W.iloc[600:]=999
    B2.cs=np.cumsum(np.nan_to_num(B2.sold),1); X2=B2.build(7,'nonlinear'); m=(X1.date<B.dates[607]).values; feat=[c for c in X1.columns if c not in meta_cols(X1)]
    leak=[c for c in feat if not np.allclose(X1.loc[m,c].values.astype(float),X2.loc[m,c].values.astype(float),equal_nan=True)]; assert not leak,leak; res['future_perturbation_leak_test']='ok'
    # 4 negatives never in the demand target; kept in raw
    raw=pd.read_pickle(O+'clean.pkl'); assert (raw['Sold Qty']<0).sum()==39; assert np.nanmin(B.sold)>=0; res['negatives_preserved_in_raw_excluded_from_target']='ok'
    # 5 predictions non-negative
    for p in glob.glob(O+'demand_predictions_h*.pkl'):
        T=pd.read_pickle(p); assert (T[[c for c in T.columns if c.startswith('pred_')]].values>=0).all()
    res['nonnegative_demand_predictions']='ok'; return res

def test_price_representation():
    from price_representation import PriceRep, apply_frozen, HZ, EPS
    import json
    B=Base(); cfg=json.load(open(O+'price_trend_config.json')); rep=PriceRep(B,cfg['method']); res={}
    te=(pd.Timestamp(SPLIT['train_end'])-B.dates[0]).days
    # 1 every TRAINING adjusted value is strictly positive; constants >= 0
    X=rep.add_features(B.build(7,'nonlinear'),7); tr,va,te_=split_masks(X); okk=X.y_P.notna().values
    assert (X.y_P[tr&okk]>0).all(); assert (rep.c>=0).all(); res['training_adjusted_prices_strictly_positive']='ok'
    # 2 reconstruction identity: actual = trend forecast + (P - c)
    d,rec=rep.reconstruct(X.y_P.values,X); assert np.allclose(rec[okk],X.y_mrp.values[okk],atol=1e-4); res['reconstruction_identity']='ok'
    # 3 constants use TRAINING data only: corrupt all prices after the training end -> constants unchanged
    import copy; B2=copy.copy(B); B2.mrp=B.mrp.copy(); B2.mrp[:,te+1:]=9999; B2.mrp_ff=pd.DataFrame(B2.mrp.T).ffill().values.T.astype(np.float32); B2.obs=~np.isnan(B2.mrp)
    r2=PriceRep(B2,cfg['method']); assert np.allclose(r2.c,rep.c); res['constants_training_only']='ok'
    # 4 trend is causal: corrupt prices after day 600 -> trend/detrended before day 600 unchanged
    B3=copy.copy(B); B3.mrp_ff=B.mrp_ff.copy(); B3.mrp_ff[:,600:]=9999; B3.mrp=B.mrp.copy(); B3.mrp[:,600:]=9999; B3.obs=B.obs.copy()
    r3=PriceRep(B3,cfg['method'],constants=(rep.c,rep.c_source,rep.c_trainmin)); assert np.allclose(np.nan_to_num(r3.L[:,:600]),np.nan_to_num(rep.L[:,:600])); res['trend_is_causal']='ok'
    return res
if __name__=='__main__': print(test_all()); print(test_price_representation())
