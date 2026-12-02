"""Part 3.4 continuous daily calendar per store-item (record status, never auto-zero) + EDA charts + full processed Excel dataset."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from config import O
inv=pd.read_pickle(O+'inventory.pkl'); df=pd.read_pickle(O+'clean.pkl')
# ---------- 3.4 continuous calendar ----------
parts=[]
for (s,i),g in inv.groupby(['Store','Item Name'],sort=False):
    cal=pd.DataFrame({'Date':pd.date_range(g.Date.min(),g.Date.max())}); cal['Store']=s; cal['Item Name']=i
    parts.append(cal.merge(g[['Date','Supply Qty','Sold Qty','MRP','Negative Sales Flag','Segment']],on='Date',how='left'))
C=pd.concat(parts,ignore_index=True)
C['Record Status']=np.where(C['Sold Qty'].isna(),'MISSING_RECORD (not imputed; sales/supply unknown)','OBSERVED')
C['Zero Sales Status']=np.where(C['Record Status']=='OBSERVED',np.where(C['Sold Qty']==0,'CONFIRMED_ZERO_SALES','NONZERO_OR_NEGATIVE'),'UNKNOWN_MISSING_RECORD')
C['Zero Supply Status']=np.where(C['Record Status']=='OBSERVED',np.where(C['Supply Qty']==0,'CONFIRMED_ZERO_SUPPLY','NONZERO'),'UNKNOWN_MISSING_RECORD')
C.to_csv(O+'continuous_calendar_store_item.csv',index=False)
print('calendar rows',len(C),C['Record Status'].str[:8].value_counts().to_dict(),C['Zero Sales Status'].value_counts().to_dict(),C['Zero Supply Status'].value_counts().to_dict())
# ---------- full processed Excel ----------
keep=['Date','Day','Store','Item Name','Supply Qty','Sold Qty','MRP','Opening Stock Display','Opening Stock','Availability','Original Sold Qty','Net Sold Qty','Closing Availability','Initial Stock Status','Negative Sales Flag','Adjustment Classification','Inventory Reconciliation Status','Gap Before Record','Segment','Net Movement','Cum Known Movement (segment)','Inferred Min Opening Stock For Segment (ESTIMATE)','Possible Stockout Censored']
X=inv[keep].copy(); X['Date']=X.Date.dt.date
with pd.ExcelWriter(O+'Processed_Dataset_Inventory.xlsx',engine='xlsxwriter') as w:
    X.to_excel(w,sheet_name='Processed_Inventory',index=False); C.assign(Date=C.Date.dt.date).to_excel(w,sheet_name='Continuous_Calendar',index=False)
    pd.read_csv(O+'negative_sales_investigation.csv').to_excel(w,sheet_name='Negative_Sales_39',index=False); pd.read_csv(O+'inventory_series_summary.csv').to_excel(w,sheet_name='Series_Summary',index=False)
# ---------- EDA charts ----------
d=df.copy(); d['Month']=d.Date.dt.to_period('M').dt.to_timestamp()
fig,axs=plt.subplots(3,2,figsize=(16,13))
m=d.groupby('Month').agg(sold=('Sold Qty','sum'),supply=('Supply Qty','sum'),rec=('Date','size')); ax=axs[0,0]; ax.plot(m.index,m.sold,label='Sold Qty'); ax.plot(m.index,m.supply,label='Supply Qty'); ax.set_title('Monthly total Sold and Supply Qty (all stores)'); ax.legend()
ax=axs[0,1]; ax.plot(m.index,m.sold/m.rec,color='tab:green'); ax.set_title('Monthly average Sold Qty per record (controls for record count)')
s=d.groupby('Store').agg(sold=('Sold Qty','sum'),supply=('Supply Qty','sum')); s.plot(kind='bar',ax=axs[1,0]); axs[1,0].set_title('Store-wise Sold vs Supply')
it=d.groupby('Item Name')['Sold Qty'].sum().sort_values(ascending=False).head(15); it[::-1].plot(kind='barh',ax=axs[1,1]); axs[1,1].set_title('Top 15 items by Sold Qty'); axs[1,1].tick_params(axis='y',labelsize=7)
wd=d.groupby(d.Date.dt.day_name())['Sold Qty'].mean().reindex(['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']); wd.plot(kind='bar',ax=axs[2,0],color='tab:purple'); axs[2,0].set_title('Average Sold Qty by weekday')
mo=d.groupby(d.Date.dt.month)['Sold Qty'].mean(); mo.plot(kind='bar',ax=axs[2,1],color='tab:orange'); axs[2,1].set_title('Average Sold Qty by month of year (seasonality; 2024-26 pooled)')
plt.tight_layout(); plt.savefig(O+'figs/eda_demand_overview.png',dpi=120); plt.close()
fig,axs=plt.subplots(2,2,figsize=(16,10)); pm=d.groupby(['Month','Store']).MRP.mean().unstack(); pm.plot(ax=axs[0,0]); axs[0,0].set_title('Average MRP by month and store'); 
top=d.groupby('Item Name')['Sold Qty'].sum().sort_values(ascending=False).head(12).index; axs[0,1].boxplot([d.loc[(d['Item Name']==i)&(d['Sold Qty']>=0),'Sold Qty'].clip(upper=40) for i in top],showfliers=False); axs[0,1].set_xticklabels([i[:12] for i in top],rotation=75,fontsize=7); axs[0,1].set_title('Daily Sold Qty distribution, top-12 items (boxplot, clipped at 40)')
v=d.groupby('Item Name').MRP.agg(lambda x:x.std()/x.mean()).sort_values(ascending=False).head(15); v[::-1].plot(kind='barh',ax=axs[1,0]); axs[1,0].set_title('Price volatility (coefficient of variation), top 15 items'); axs[1,0].tick_params(axis='y',labelsize=7)
st_=d.groupby('Store').apply(lambda g:(g['Sold Qty'].sum()/g['Supply Qty'].sum()*100)); st_.plot(kind='bar',ax=axs[1,1],color='tab:red'); axs[1,1].set_title('Sell-through % by store (Sold/Supply x100)')
plt.tight_layout(); plt.savefig(O+'figs/eda_price_supply_overview.png',dpi=120); plt.close()
sm=pd.DataFrame({'zero_sales_pct':d.groupby(d.Date.dt.year)['Sold Qty'].apply(lambda x:(x==0).mean()*100)}); print(sm.round(1).to_dict())
