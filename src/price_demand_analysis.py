"""Part 8: price-demand relationship. log(Sold) = b0 + b1 log(MRP) + controls, series fixed effects, week-clustered SEs.
CAUTION: MRP is a list price, not a verified transaction price, and price changes are not randomised (they follow supply/season) => b1 is an ASSOCIATION, not a causal elasticity."""
import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from stats_utils import *
from config import O
df=pd.read_pickle(O+'clean.pkl'); W=pd.read_pickle(O+'weather_daily.pkl'); sd=json.load(open(O+'weather_standardisation.json'))
d=df[df['Sold Qty']>=0].reset_index(drop=True); idx=(d.Date-W.index[0]).dt.days.values
d['T']=((W.temp_avg.values-sd['mean']['T'])/sd['sd']['T'])[idx]; d['P']=((np.log1p(W.precip.values)-sd['mean']['P'])/sd['sd']['P'])[idx]
d['H']=((W.humidity.values-sd['mean']['H'])/sd['sd']['H'])[idx]
d['lm']=np.log(d.MRP); d['t']=idx/len(W); d['dow']=d.Date.dt.dayofweek; iso=d.Date.dt.isocalendar(); d['wk']=(iso.year*100+iso.week).values
DOW=pd.get_dummies(d.dow,drop_first=True,prefix='d').astype(float)
stores=sorted(d.Store.unique()); cats=sorted(d.category.unique())
def reg(sel,yv,cols_df,fe,wk):
    Xw=within(cols_df[sel].values,fe[sel]); yw=within(yv[sel].reshape(-1,1),fe[sel]).ravel(); b,se,V,e,G=ols_cluster(yw,Xw,wk[sel]); return b,se,V,list(cols_df.columns),G,len(yw)
def run(label,sel,yv,extra=None,fe_col='series'):
    cols=pd.concat([d[['lm','t','T','H','P']],DOW]+([extra] if extra is not None else []),axis=1)
    return reg(sel,yv,cols,d[fe_col].values,d.wk.values)
rows=[]
pos=(d['Sold Qty']>0).values; y_pos=np.log(d['Sold Qty'].clip(lower=1).values); y_1p=np.log1p(d['Sold Qty'].values)
allm=np.ones(len(d),bool)
# raw correlations (within series)
lm_w=d.lm-d.groupby('series').lm.transform('mean'); y_w=pd.Series(y_pos,index=d.index)[pos]; ys=y_w-d.loc[pos].groupby('series').apply(lambda g:pd.Series(y_pos[g.index],index=g.index).mean()).reindex(d.loc[pos,'series']).values
cor=dict(pearson_within=np.corrcoef(lm_w[pos],ys)[0,1],spearman_within=stats.spearmanr(lm_w[pos],ys)[0],n=int(pos.sum()))
print('within-series correlation log MRP vs log Sold (Sold>0):',cor)
for nm,sel,yv in [('log Sold (Sold>0)',pos,y_pos),('log1p Sold (all rows)',allm,y_1p),('log Sold (Sold>0) & Sold<Supply (not obviously supply-constrained)',pos&(d['Sold Qty']<d['Supply Qty']).values,y_pos),
                  ('log Sold (Sold>0) & Sold>=Supply (possibly supply-constrained)',pos&(d['Sold Qty']>=d['Supply Qty']).values,y_pos)]:
    b,se,V,cols,G,n=run(nm,sel,yv); i=cols.index('lm'); rows.append(dict(spec='Pooled: '+nm,elasticity=b[i],se=se[i],ci_lo=b[i]-1.96*se[i],ci_hi=b[i]+1.96*se[i],p=2*(1-stats.t.cdf(abs(b[i]/se[i]),G-1)),n=n))
# add supply control
d['ls']=np.log1p(d['Supply Qty']); b,se,V,cols,G,n=reg(pos,y_pos,pd.concat([d[['lm','t','T','H','P','ls']],DOW],axis=1),d.series.values,d.wk.values); i=0
rows.append(dict(spec='Pooled: log Sold (Sold>0), controlling log1p(Supply)',elasticity=b[i],se=se[i],ci_lo=b[i]-1.96*se[i],ci_hi=b[i]+1.96*se[i],p=2*(1-stats.t.cdf(abs(b[i]/se[i]),G-1)),n=n))
# hierarchical: store / category / weather interactions on log Sold (Sold>0)
st_i=pd.concat([d.lm.mul((d.Store==s).astype(float)).rename('lm_x_'+s) for s in stores[1:]],axis=1); ct_i=pd.concat([d.lm.mul((d.category==c).astype(float)).rename('lm_x_'+c) for c in cats[1:]],axis=1)
w_i=pd.DataFrame({'lm_x_T':d.lm*d['T'],'lm_x_P':d.lm*d['P']}); hr=[]
prev=None
for nm,ex in [('H0 controls + logMRP',None),('H1 + logMRP x store',st_i),('H2 + logMRP x store + x category',pd.concat([st_i,ct_i],axis=1)),('H3 + logMRP x store + x category + x weather (T,P)',pd.concat([st_i,ct_i,w_i],axis=1))]:
    b,se,V,cols,G,n=run(nm,pos,y_pos,ex); Xw=within(pd.concat([d[['lm','t','T','H','P']],DOW]+([ex] if ex is not None else []),axis=1)[pos].values,d.series.values[pos]); yw=within(y_pos[pos].reshape(-1,1),d.series.values[pos]).ravel(); r2=1-((yw-Xw@b)**2).sum()/(yw@yw)
    new=[c for c in cols if c.startswith('lm_x_')]; 
    if prev is not None: ii=[cols.index(c) for c in new if c not in prev]; F,p,q=wald_F(b,V,ii,G)
    else: F,p,q=np.nan,np.nan,0
    hr.append(dict(model=nm,within_R2=r2,F_for_added_interactions=F,df1=q,p=p,base_elasticity=b[0])); prev=cols
HR=pd.DataFrame(hr); HR.to_csv(O+'price_demand_hierarchical.csv',index=False); print(HR.round(4).to_string(index=False))
# store and item elasticities
def level_tab(col,minrows=300):
    out=[]
    for k in sorted(d[col].unique()):
        sel=pos&(d[col]==k).values
        if sel.sum()<minrows or d.loc[sel,'MRP'].nunique()<3: continue
        b,se,V,cols,G,n=run(k,sel,y_pos); out.append(dict(name=k,elasticity=b[0],se=se[0],p=2*(1-stats.t.cdf(abs(b[0]/se[0]),G-1)),n=n,mean_MRP=d.loc[sel,'MRP'].mean(),category=d.loc[sel,'category'].iloc[0] if col=='Item Name' else ''))
    t=pd.DataFrame(out); t['q']=bh_fdr(t.p.values); t['ci_lo']=t.elasticity-1.96*t.se; t['ci_hi']=t.elasticity+1.96*t.se; return t
S=level_tab('Store'); I=level_tab('Item Name'); S.to_csv(O+'price_elasticity_by_store.csv',index=False); I.to_csv(O+'price_elasticity_by_item.csv',index=False)
R=pd.DataFrame(rows); R.to_csv(O+'price_demand_pooled.csv',index=False); print(R.round(4).to_string(index=False)); print(S.round(3).to_string(index=False))
print('items: n=',len(I),' negative&sig(q<.05):',int(((I.elasticity<0)&(I.q<.05)).sum()),' positive&sig:',int(((I.elasticity>0)&(I.q<.05)).sum()),' median elasticity',round(I.elasticity.median(),3))
print(I.sort_values('elasticity').head(6)[['name','elasticity','ci_lo','ci_hi','q']].round(3).to_string(index=False)); print(I.sort_values('elasticity').tail(4)[['name','elasticity','ci_lo','ci_hi','q']].round(3).to_string(index=False))
I=I.sort_values('elasticity'); fig,ax=plt.subplots(figsize=(7,11)); ax.errorbar(I.elasticity,range(len(I)),xerr=1.96*I.se,fmt='o',color='k',ecolor='gray',ms=3); ax.set_yticks(range(len(I))); ax.set_yticklabels(I.name,fontsize=6); ax.axvline(0,color='r'); ax.set_xlabel('Association: dlog(Sold)/dlog(MRP), within-series (NOT causal)'); plt.tight_layout(); plt.savefig(O+'figs/price_elasticity_by_item.png',dpi=130)
json.dump(cor,open(O+'price_demand_correlation.json','w'))
