"""OPTIONAL backends listed in the project specification (XGBoost, LightGBM, CatBoost, SARIMAX, stacked LSTM).
STATUS: these libraries were not installed when the reported results were produced, so this file has NOT been executed and NO result in the report comes from it.
It is provided so that, once `pip install -r requirements.txt` has been run on your machine, the same feature matrices can be used to benchmark them.
Usage:  from optional_backends import available, fit_optional;  fit_optional(Xtr, ytr, Xva, yva, features, target='demand')"""
import numpy as np
def available():
    out={}
    for m in ['xgboost','lightgbm','catboost','statsmodels','tensorflow','torch','shap']:
        try: __import__(m); out[m]=True
        except Exception: out[m]=False
    return out
def fit_optional(Xtr,ytr,Xva,yva,features,target='demand'):
    res={}; av=available(); cats=['store_code','item_code','cat_code']
    if av['xgboost']:
        import xgboost as xgb
        m=xgb.XGBRegressor(n_estimators=600,learning_rate=0.05,max_depth=6,subsample=0.8,colsample_bytree=0.8,reg_lambda=2.0,objective='count:poisson' if target=='demand' else 'reg:squarederror',tree_method='hist',early_stopping_rounds=40)
        m.fit(Xtr[features],ytr,eval_set=[(Xva[features],yva)],verbose=False); res['XGBoost']=m
    if av['lightgbm']:
        import lightgbm as lgb
        m=lgb.LGBMRegressor(n_estimators=800,learning_rate=0.05,num_leaves=63,max_depth=-1,feature_fraction=0.8,reg_lambda=2.0,objective='poisson' if target=='demand' else 'regression',verbose=-1)
        m.fit(Xtr[features],ytr,eval_set=[(Xva[features],yva)],callbacks=[lgb.early_stopping(40,verbose=False)]); res['LightGBM']=m
    if av['catboost']:
        from catboost import CatBoostRegressor
        m=CatBoostRegressor(iterations=800,depth=6,learning_rate=0.05,l2_leaf_reg=3,loss_function='Poisson' if target=='demand' else 'RMSE',verbose=0,cat_features=[features.index(c) for c in cats if c in features])
        m.fit(Xtr[features],ytr,eval_set=(Xva[features],yva),early_stopping_rounds=40); res['CatBoost']=m
    return res
def sarimax_series(y,exog=None,order=(1,0,1),seasonal=(1,0,1,7)):
    """per-series SARIMAX on the continuous calendar (missing days = NaN, handled by the state-space model)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    return SARIMAX(y,exog=exog,order=order,seasonal_order=seasonal,enforce_stationarity=False,enforce_invertibility=False).fit(disp=False)
def lstm_sequences(series_matrix,lookback=14,horizon=1):
    """Build sequences PER store-item series only (never across unrelated series). series_matrix: (S,T) with NaN for missing days; fit scalers on TRAIN columns only."""
    S,T=series_matrix.shape; Xs=[];ys=[]
    for i in range(S):
        v=series_matrix[i]
        for t in range(lookback,T-horizon+1):
            w=v[t-lookback:t]; tgt=v[t+horizon-1]
            if not np.isnan(w).any() and not np.isnan(tgt): Xs.append(w); ys.append(tgt)
    return np.array(Xs)[...,None],np.array(ys)
def build_stacked_lstm(lookback,n_feat=1,units=(64,32),dropout=0.2,lr=1e-3):
    import tensorflow as tf
    m=tf.keras.Sequential([tf.keras.layers.Input((lookback,n_feat)),tf.keras.layers.LSTM(units[0],return_sequences=True),tf.keras.layers.Dropout(dropout),tf.keras.layers.LSTM(units[1]),tf.keras.layers.Dropout(dropout),tf.keras.layers.Dense(1,activation='softplus')])
    m.compile(optimizer=tf.keras.optimizers.Adam(lr),loss='mse'); return m   # use callbacks=[EarlyStopping(patience=8,restore_best_weights=True)]
