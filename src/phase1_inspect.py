import pandas as pd, numpy as np, json
from config import O
from data_loader import load_raw
df = load_raw()
R = {}
R['rows'], R['cols'] = df.shape
R['stores'] = sorted(df['Store'].dropna().unique().tolist())
R['n_items'] = df['Item Name'].nunique()
R['date_min'], R['date_max'] = str(df.Date.min().date()), str(df.Date.max().date())
R['n_dates'] = df.Date.nunique()
R['expected_days'] = (df.Date.max()-df.Date.min()).days+1
R['missing_calendar_dates'] = [str(d.date()) for d in pd.date_range(df.Date.min(), df.Date.max()).difference(df.Date.unique())]
miss = df.isna().sum(); R['missing_values'] = miss[miss>0].to_dict()
R['full_dup_rows'] = int(df.duplicated().sum())
R['key_dup_rows'] = int(df.duplicated(['Date','Store','Item Name']).sum())
R['neg_sold'] = int((df['Sold Qty']<0).sum())
R['neg_supply'] = int((df['Supply Qty']<0).sum())
R['zero_sold'] = int((df['Sold Qty']==0).sum())
R['zero_supply'] = int((df['Supply Qty']==0).sum())
R['zero_mrp_or_neg'] = int((df['MRP']<=0).sum())
R['sold_gt_supply'] = int((df['Sold Qty']>df['Supply Qty']).sum())
R['dtypes_nonnumeric'] = {c:str(t) for c,t in df.dtypes.items() if t==object}
for c in ['Supply Qty','Sold Qty','MRP']:
    s=df[c].dropna(); q1,q3=s.quantile([.25,.75]); i=q3-q1
    R['outliers_iqr_'+c]=int(((s<q1-3*i)|(s>q3+3*i)).sum())
    R[c+'_desc']=s.describe().round(3).to_dict()
# items / stores
st = df.groupby('Store').agg(rows=('Date','size'), items=('Item Name','nunique'), d0=('Date','min'), d1=('Date','max'))
R['store_table']=st.astype(str).to_dict('index')
g = df.groupby(['Store','Item Name'])
R['n_store_item']=g.ngroups
R['store_item_len']=g.size().describe().round(1).to_dict()
# weather duplication: is weather constant per date (across stores/items)?
wcols=[c for c in df.columns if c not in ['Date','Day','Store','Item Name','Supply Qty','Sold Qty','MRP']]
nun = df.groupby('Date')[wcols].nunique().max()
R['weather_vary_within_date_max_unique']=nun.to_dict()
R['weather_unique_per_date_store']=int(df.groupby(['Date','Store'])[wcols].nunique().max().max())
# duplicated weather columns
num=df[wcols].select_dtypes('number')
dups=[(a,b) for i,a in enumerate(num.columns) for b in num.columns[i+1:] if num[a].equals(num[b])]
R['identical_weather_cols']=dups
dd=df.drop_duplicates('Date')[['Date']+list(num.columns)]
cm=dd[num.columns].corr().abs()
hi=[(a,b,round(cm.loc[a,b],3)) for i,a in enumerate(cm.columns) for b in cm.columns[i+1:] if cm.loc[a,b]>0.95]
R['high_corr_pairs_gt_0.95_unique_dates']=hi
R['constant_weather_cols']=[c for c in num.columns if num[c].nunique()<=1]
# price variation
pv = g['MRP'].agg(['nunique','min','max','mean'])
R['items_with_price_change_pct']=round(float((pv['nunique']>1).mean()*100),1)
R['mrp_range_ratio_median']=round(float((pv['max']/pv['min']).median()),3)
# Day consistency
chk = (df.Date.dt.day_name()!=df.Day).sum(); R['day_name_mismatch']=int(chk)
R['day_values']=df.Day.unique().tolist()
# negative detail
neg=df[df['Sold Qty']<0]
R['neg_by_store']=neg.Store.value_counts().to_dict()
R['neg_summary']=neg['Sold Qty'].describe().round(2).to_dict()
R['neg_first_date_of_series']=int(sum(neg.apply(lambda r: r.Date==df[(df.Store==r.Store)&(df['Item Name']==r['Item Name'])].Date.min(),axis=1)))
json.dump(R,open(''+O+'phase1.json','w'),indent=1,default=str)
print(json.dumps(R,indent=1,default=str)[:9000])
