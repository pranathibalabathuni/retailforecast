"""Explainability for the detrended pipeline (permutation importance by feature group; SHAP not used for the reported results)."""
import numpy as np, pandas as pd, joblib, json
from modeling_core import *
from price_representation import *
rng=np.random.default_rng(5); B=Base(); cfg=json.load(open(O+'price_trend_config.json')); rep=PriceRep(B,cfg['method']); h=7
def groups(f):
    g={'Sold history':[c for c in f if c.startswith('sold_') or c in('obs_rate28','days_since_record','series_age')],'Supply history':[c for c in f if c.startswith('supply_')],'Actual MRP history':[c for c in f if c.startswith('mrp_')],
       'Detrended price history (P lags/rolling)':[c for c in f if c.startswith('p_') and c not in('p_target','p_target_vs_last')],'Planned/target price (P)':[c for c in f if c in('p_target','p_target_vs_last')],'Trend features (separate)':[c for c in f if c.startswith('trend_')],
       'Weather':[c for c in f if c.startswith('w_')],'Calendar':[c for c in f if c in CAL],'Store/item/category identity':[c for c in f if c in IDS]}
    return {k:v for k,v in g.items() if v}
def perm(model,X,y,f,tf):
    base=np.abs(y-tf(model.predict(X[f]))).mean(); out=[]
    for g,cols in groups(f).items():
        d=[]
        for _ in range(3): Z=X[f].copy(); Z[cols]=Z[cols].values[rng.permutation(len(Z))]; d.append(np.abs(y-tf(model.predict(Z))).mean()-base)
        out.append(dict(group=g,n_features=len(cols),importance=np.mean(d),sd=np.std(d)))
    return pd.DataFrame(out).sort_values('importance',ascending=False).assign(base_MAE=base,horizon=h)
X=rep.add_features(B.build(h,'nonlinear'),h); tr,va,te=split_masks(X)
art=joblib.load(O+f'models/price_dt_HistGB_h{h}.joblib'); f=art['features']; m=te&X.y_P.notna().values; Xt=X.loc[m].sample(9000,random_state=0)
G=perm(art['model'],Xt,(Xt.y_P-Xt.p_last).values,f,lambda p:p); G.to_csv(O+'explain_price_dt_group_importance_h7.csv',index=False); print(G.round(4).to_string(index=False))
art=joblib.load(O+f'models/demand_dt_B1_h{h}.joblib'); f=art['features']; m=te&(X.y_sold>=0).values; Xt=X.loc[m].sample(9000,random_state=0)
G2=perm(art['model'],Xt,Xt.y_sold.values,f,lambda p:np.maximum(p,0)); G2.to_csv(O+'explain_demand_dt_group_importance_h7.csv',index=False); print(G2.round(4).to_string(index=False))
