"""30-day integrated forecast export for every ACTIVE series in the POSITIVE ADJUSTED DETRENDED mode (reconstructed to actual rupees). Companion of batch_forecast.py (actual mode)."""
import numpy as np, pandas as pd, time, shutil, os
from forecasting import *
from config import O
fc=Forecaster(); B=fc.B; rep=fc._rep(); o=B.T-1; H=30; STRICT_=WEATHER_SCENARIOS[0]
lastrec=B.df.groupby('si').ti.max(); active=lastrec[lastrec>=o-30].index.values; meta=B.df.drop_duplicates('si').set_index('si'); out=[]
for k in range(1,H+1):
    hm=bucket(k); fr=pd.DataFrame({'si':active,'ti':o+k,'Date':B.dates[0]+pd.Timedelta(days=int(o+k)),'Store':meta.loc[active,'Store'].values,'Item Name':meta.loc[active,'Item Name'].values,'Sold Qty':np.nan,'MRP':np.nan,'Supply Qty':np.nan})
    Xp=B.build(k,'nonlinear',planned_price=False,target=fr); rep.add_features(Xp,k); choice,q=fc._dt_choice(hm); pl=Xp.p_last.values
    if choice.startswith('pred_'):
        nm=choice[5:]; pm=fc.model(f"price_dt_{nm.split(' ')[0].replace('-','_')}_h{hm}"); Phat=pl+pm['model'].predict(Xp[pm['features']]); w=pm['conformal_q90_rel_trend']*np.maximum(Xp.trend_level.values,1)
    else:
        Phat={'Detrended persistence (P = last P)':pl,'Detrended seasonal naive (same weekday)':Xp.p_same_dow.fillna(Xp.p_last).values,'Detrended moving average 28d':Xp.p_ma28.fillna(Xp.p_last).values}[choice[3:]]; w=q*np.maximum(np.abs(Xp.trend_fc.values),1)
    c=Xp.adj_const.values; tfc=Xp.trend_fc.values; rec=tfc+Phat-c
    Xd=Xp.copy(); Xd['p_target']=Phat; Xd['p_target_vs_last']=Phat-pl; dm=fc.model(f'demand_dt_B1_h{hm}'); ok=~np.isnan(pl); pred=np.full(len(Xd),np.nan); pred[ok]=np.maximum(dm['model'].predict(Xd.loc[ok,dm['features']]),0)
    lo,hi=interval(np.nan_to_num(pred),dm.get('conformal_q90',np.nan)); ma28=Xp.sold_ma28.values; last=Xp.mrp_last.values
    flag=np.where(~ok,'NO_PRICE_HISTORY_AT_ORIGIN',np.where(Phat<=0,'PREDICTED_P_NONPOSITIVE',np.where(rec<=0,'RECONSTRUCTED_ACTUAL_PRICE_NONPOSITIVE (investigate)','')))
    out.append(pd.DataFrame({'Date':fr.Date,'Store':fr.Store,'Item':fr['Item Name'],'Horizon_day':k,'Price_Mode':'Positive Adjusted Detrended Price','Predicted MRP (reconstructed, Rs)':rec,'Predicted Demand':pred,'Expected Revenue (Rs)':rec*pred,'Weather Scenario':STRICT_,
        'Lower Price Bound':rec-w,'Upper Price Bound':rec+w,'Lower Demand Bound':np.where(ok,lo,np.nan),'Upper Demand Bound':np.where(ok,hi,np.nan),'Last observed MRP':last,'Estimated Trend Forecast (Rs)':tfc,'Adjustment Constant':c,'Predicted Positive Adjusted Detrended Price':Phat,'Predicted Raw Detrended Price':Phat-c,
        'Expected Price Change %':(rec/last-1)*100,'Expected Demand Change %':np.where(ma28>0,(pred/ma28-1)*100,np.nan),'Flag':flag}))
F=pd.concat(out,ignore_index=True); F.to_csv(O+'forecast_export_all_active_series_30d_detrended.csv',index=False)
with pd.ExcelWriter(O+'forecast_export_all_active_series_30d_detrended.xlsx',engine='xlsxwriter') as wr: F.assign(Date=F.Date.dt.date).to_excel(wr,sheet_name='Forecast_30d_Detrended',index=False)
for ext in ['csv','xlsx']:
    s=O+f'forecast_export_all_active_series_30d.{ext}'
    if os.path.exists(s): shutil.copy(s,O+f'forecast_export_all_active_series_30d_actual.{ext}')
print(F.shape,'flagged rows:',int((F.Flag!='').sum()),F.Flag.value_counts().to_dict())
