"""Phase 3: EDA at overall / store / item / store-item level. Writes tables to outputs/eda_tables.xlsx."""
import pandas as pd, numpy as np
from data_loader import load_raw
from config import O
df=load_raw().sort_values(['Store','Item Name','Date'])
df['Year']=df.Date.dt.year; df['Month']=df.Date.dt.to_period('M').astype(str); df['Week']=df.Date.dt.to_period('W').astype(str)
def summ(g):
    a=g.agg(records=('Date','size'),total_sold=('Sold Qty','sum'),total_supply=('Supply Qty','sum'),avg_daily_sold=('Sold Qty','mean'),
            max_sold=('Sold Qty','max'),min_sold=('Sold Qty','min'),zero_sales_pct=('Sold Qty',lambda x:round(100*(x==0).mean(),1)),
            avg_mrp=('MRP','mean'),min_mrp=('MRP','min'),max_mrp=('MRP','max'),mrp_std=('MRP','std'))
    a['sell_through_pct']=np.where(a.total_supply>0,(100*a.total_sold/a.total_supply).round(1),np.nan)  # zero-supply -> NaN, handled separately
    return a.round(3)
T={}
T['overall']=summ(df.assign(k='all').groupby('k'))
T['by_store']=summ(df.groupby('Store'))
T['by_item']=summ(df.groupby('Item Name')).sort_values('total_sold',ascending=False)
T['by_store_item']=summ(df.groupby(['Store','Item Name']))
T['by_year']=summ(df.groupby('Year'))
mon=df.groupby('Month').agg(sold=('Sold Qty','sum'),supply=('Supply Qty','sum'),avg_mrp=('MRP','mean'),records=('Date','size'))
mon['sold_per_record']=mon.sold/mon.records; mon['mom_growth_pct']=(mon.sold_per_record.pct_change()*100).round(1); T['monthly']=mon.round(3)
T['weekday']=df.groupby('Day').agg(avg_sold=('Sold Qty','mean'),avg_supply=('Supply Qty','mean'),records=('Date','size')).round(3)
T['month_of_year']=df.groupby(df.Date.dt.month).agg(avg_sold=('Sold Qty','mean'),avg_supply=('Supply Qty','mean'),avg_mrp=('MRP','mean')).round(3)
# supply-demand gap
df['gap']=df['Supply Qty']-df['Sold Qty']
T['supply_demand_gap_by_item']=df.groupby('Item Name').agg(mean_gap=('gap','mean'),sd_supply=('Supply Qty','std'),cv_supply=('Supply Qty',lambda x:x.std()/x.mean() if x.mean()>0 else np.nan),
      pct_sold_gt_supply=('gap',lambda x:round(100*(x<0).mean(),1)),pct_zero_supply=('Supply Qty',lambda x:round(100*(x==0).mean(),1))).round(3)
# price changes within series
df['mrp_chg']=df.groupby(['Store','Item Name'])['MRP'].diff(); df['mrp_pct']=df.groupby(['Store','Item Name'])['MRP'].pct_change()*100
p=df.groupby('Item Name').agg(n_changes=('mrp_chg',lambda x:int((x.fillna(0)!=0).sum())),mean_abs_pct_chg=('mrp_pct',lambda x:x.abs().mean()),
     price_cv=('MRP',lambda x:x.std()/x.mean()),mrp_min=('MRP','min'),mrp_max=('MRP','max')).round(3); T['price_volatility_by_item']=p.sort_values('price_cv',ascending=False)
sp=df.groupby(['Item Name','Store'])['MRP'].mean().unstack().round(2); sp['max_store_gap_pct']=((sp.max(axis=1)-sp.min(axis=1))/sp.min(axis=1)*100).round(1); T['store_price_differences']=sp
T['monthly_price_by_store']=df.groupby(['Month','Store'])['MRP'].mean().unstack().round(2)
# demand growth: first vs last 12 months per item (same store-days, per-record average)
a=df[df.Date<'2025-01-01'].groupby('Item Name')['Sold Qty'].mean(); b=df[df.Date>='2025-09-01'].groupby('Item Name')['Sold Qty'].mean()
gr=pd.DataFrame({'avg_sold_2024':a,'avg_sold_since_2025-09':b}); gr['change_pct']=((gr.iloc[:,1]/gr.iloc[:,0]-1)*100).round(1); T['item_demand_change']=gr.sort_values('change_pct')
with pd.ExcelWriter(O+'eda_tables.xlsx') as w:
    for k,v in T.items(): v.to_excel(w,sheet_name=k[:31])
for k in ['overall','by_store','by_year']: print(k); print(T[k].to_string())
print(T['by_item'].head(8)[['total_sold','avg_daily_sold','zero_sales_pct','avg_mrp','sell_through_pct']].to_string())
print(T['weekday'].to_string()); print(T['month_of_year'].to_string())
print(T['item_demand_change'].head(4).to_string()); print(T['item_demand_change'].tail(4).to_string())
print(T['price_volatility_by_item'].head(5).to_string())
print('zero-supply rows with sold>0:',int(((df['Supply Qty']==0)&(df['Sold Qty']>0)).sum()))
