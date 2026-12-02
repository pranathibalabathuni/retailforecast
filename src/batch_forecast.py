"""Forecast exports: integrated 30-day forecast (price -> demand -> revenue) for every ACTIVE store-item series + 7-day inventory recommendation table.
Active = has a record within 30 days of the end of the data. Origin = last data date. Strict weather (no future weather)."""
import numpy as np, pandas as pd, time
from forecasting import *
from inventory_recommendations import recommend
from config import O
fc=Forecaster(); B=fc.B; o=B.T-1; H=30
lastrec=B.df.groupby('si').ti.max(); active=lastrec[lastrec>=o-30].index.values; meta=B.df.drop_duplicates('si').set_index('si')
print('active series',len(active),'of',len(B.series),flush=True); qn=fc.naive_q(); out=[]; t0=time.time()
for k in range(1,H+1):
    hm=bucket(k)
    fr=pd.DataFrame({'si':active,'ti':o+k,'Date':B.dates[0]+pd.Timedelta(days=int(o+k)),'Store':meta.loc[active,'Store'].values,'Item Name':meta.loc[active,'Item Name'].values,'Sold Qty':np.nan,'MRP':np.nan,'Supply Qty':np.nan})
    Xp=B.build(k,'nonlinear',planned_price=True,target=fr); last=Xp.mrp_last.values; base=np.where(np.isnan(last),Xp.item.map(fc.item_mean).fillna(fc.item_mean.mean()).values,last)
    mrp=base.copy(); w=qn[str(hm)]*base; Xp['mrp_target']=mrp; Xp['mrp_target_vs_last']=mrp/Xp.mrp_last-1
    dm=fc.model(f'demand_HistGB_plannedprice_h{hm}'); pred=np.maximum(dm['model'].predict(Xp[dm['features']]),0); lo,hi=interval(pred,dm['conformal_q90'])
    ma28=Xp.sold_ma28.values
    out.append(pd.DataFrame({'Date':fr.Date,'Store':fr.Store,'Item':fr['Item Name'],'Horizon_day':k,'Predicted MRP':mrp,'Predicted Demand':pred,'Expected Revenue':mrp*pred,'Weather Scenario':WEATHER_SCENARIOS[0],
        'Lower Price Bound':mrp-w,'Upper Price Bound':mrp+w,'Lower Demand Bound':lo,'Upper Demand Bound':hi,'Last observed MRP':last,'Expected Price Change %':(mrp/last-1)*100,'Trailing 28d avg Sold (origin)':ma28,
        'Expected Demand Change %':np.where(ma28>0,(pred/ma28-1)*100,np.nan)}))
    if k%10==0: print('k',k,round(time.time()-t0),'s',flush=True)
F=pd.concat(out,ignore_index=True); F.to_csv(O+'forecast_export_all_active_series_30d.csv',index=False)
with pd.ExcelWriter(O+'forecast_export_all_active_series_30d.xlsx',engine='xlsxwriter') as w:
    F.assign(Date=F.Date.dt.date).to_excel(w,sheet_name='Integrated_Forecast_30d',index=False)
    S=F.groupby(['Store','Item']).agg(Total_Predicted_Demand_30d=('Predicted Demand','sum'),Avg_Daily_Demand=('Predicted Demand','mean'),Avg_Predicted_MRP=('Predicted MRP','mean'),Total_Expected_Revenue_30d=('Expected Revenue','sum')).reset_index(); S.to_excel(w,sheet_name='Summary_per_series',index=False)
print(F.shape,'total predicted demand',F['Predicted Demand'].sum().round(0),flush=True)
# inventory recommendation table (7 days, lead time 2, service level 90%) -- absolute stock unknown
rows=[]
for (s,i),g in F.groupby(['Store','Item']):
    G=g[g.Horizon_day<=7].rename(columns={'Item':'Item','Predicted Demand':'Predicted_Demand','Lower Demand Bound':'Lower_Demand_Bound','Upper Demand Bound':'Upper_Demand_Bound'}); G=G.assign(Store=s,Item=i)
    rec,_=recommend(G,2,0.90,None); rows.append(rec)
R=pd.DataFrame(rows); R.to_csv(O+'inventory_recommendations_all_active_series_7d.csv',index=False); print(R[['Forecast_demand_total','Safety_stock','Gross_supply_requirement_horizon']].describe().round(2))
