"""Dedicated precipitation analysis (Part 6 / 6.1): rainfall, cumulative rainfall, rainfall categories, thresholds, lags, rain spells,
for Sold Qty, MRP and Supply. Date-level (n=974) AND row-level (series FE, week-clustered SE). Seasonality (month) adjusted and unadjusted.
NOTE: the 'Chance of Rain (%)' / 'Chance of Rem Dry (%)' columns are constant 0 in this file and carry no information."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from stats_utils import *
from config import O
rng=np.random.default_rng(11)
df=pd.read_pickle(O+'clean.pkl'); W=pd.read_pickle(O+'weather_daily.pkl'); T=len(W); dates=W.index
pr=W.precip
V=pd.DataFrame(index=dates)
V['precip_mm']=pr; V['log1p_precip']=np.log1p(pr); V['rain_day (>0.5mm)']=(pr>0.5).astype(float); V['heavy_rain_day (>=20mm)']=(pr>=20).astype(float)
for w in [3,7,14]: V[f'cum_precip_{w}d']=pr.rolling(w,min_periods=1).sum()
for L in [1,2,3,7,14]: V[f'precip_lag{L}']=pr.shift(L)
V['rain_days_last7']=(pr>0.5).astype(float).rolling(7,min_periods=1).sum()
ds=[]; c=0
for x in (pr.values>0.5): c=0 if not x else c+1; ds.append(c)
V['consecutive_rain_days']=ds
dry=[];c=0
for x in (pr.values>0.5): c=0 if x else c+1; dry.append(c)
V['consecutive_dry_days']=dry
V=V.bfill()
bins=[-.1,0.05,5,20,200]; labs=['dry (<=0.05mm)','light (0.05-5)','moderate (5-20)','heavy (>20)']; band=pd.cut(pr,bins,labels=labs)
# ---- date-level indices
d=df[df['Sold Qty']>=0].copy()
for nm,col,f in [('Demand','Sold Qty',np.log1p),('Price','MRP',np.log),('Supply','Supply Qty',np.log1p)]:
    d[nm]=f(d[col]); d[nm]=d[nm]-d.groupby('series')[nm].transform('mean')
D=d.groupby('Date')[['Demand','Price','Supply']].mean().reindex(dates)
dow=pd.get_dummies(dates.dayofweek,drop_first=True).astype(float).values; t=np.arange(T)/T; mon=pd.get_dummies(dates.month,drop_first=True).astype(float).values
def resid(v,Z): Z=np.column_stack([np.ones(len(Z)),Z]); return v-Z@np.linalg.lstsq(Z,v,rcond=None)[0]
Z1=np.column_stack([dow,t]); Z2=np.column_stack([dow,t,mon]); rows=[]
for tg in D.columns:
    y=D[tg].values; mi=mutual_info_regression(V.values,y,random_state=0)
    for j,v in enumerate(V.columns):
        x=V[v].values; pr_,pp=stats.pearsonr(x,y); sr,sp=stats.spearmanr(x,y); kr,kp=stats.kendalltau(x,y); ne=n_eff(x,y); lo,hi=fisher_ci(pr_,ne)
        p_ne=2*(1-stats.t.cdf(abs(pr_)*np.sqrt((ne-2)/(1-pr_**2)),ne-2))
        out=dict(target=tg,variable=v,pearson=pr_,CI95_lo=lo,CI95_hi=hi,p_pearson_neff=p_ne,spearman=sr,p_spearman=sp,kendall=kr,p_kendall=kp,mutual_info=mi[j],r_squared=pr_**2,n_eff=round(ne,1))
        for nm,Z in [('partial_dow_trend',Z1),('partial_dow_trend_month',Z2)]:
            xr,yr=resid(x,Z),resid(y,Z); r=np.corrcoef(xr,yr)[0,1]; ne2=n_eff(xr,yr); df_=max(ne2-2-Z.shape[1],3); out[nm]=r; out['p_'+nm]=2*(1-stats.t.cdf(abs(r)*np.sqrt(df_/(1-r**2)),df_))
        rows.append(out)
C=pd.DataFrame(rows)
for p in ['p_pearson_neff','p_spearman','p_kendall','p_partial_dow_trend','p_partial_dow_trend_month']: C['q_'+p[2:]]=bh_fdr(C[p].values)
C.to_csv(O+'precip_correlations.csv',index=False)
# ---- rain bands: means of month-adjusted/unadjusted residual demand, Kruskal + circular-shift permutation test
bt=[]
for tg in D.columns:
    for adj,Z in [('no month control',Z1),('month-adjusted',Z2)]:
        y=D[tg].values; r=resid(y,Z); g=pd.DataFrame({'r':r,'band':band.values}).groupby('band',observed=True).r.agg(['mean','std','count']); g['se']=g['std']/np.sqrt(g['count']); g['target']=tg; g['adjustment']=adj
        def F(bv):
            gm=pd.DataFrame({'r':r,'b':bv}).groupby('b').r; n=gm.count(); m=gm.mean(); return float((n*(m-r.mean())**2).sum()/((r-r.mean())**2).sum())
        f0=F(band.values); null=[F(np.roll(band.values,rng.integers(30,T-30))) for _ in range(500)]; g['between_band_R2']=f0; g['p_permutation']=(1+sum(n>=f0 for n in null))/501
        g['kruskal_p_naive']=stats.kruskal(*[r[(band==b).values] for b in labs])[1]; bt.append(g.reset_index())
B=pd.concat(bt); B.to_csv(O+'precip_band_effects.csv',index=False)
# ---- lag profile (date-level partial corr), with block bootstrap CI
lagrows=[]
for tg in D.columns:
    for adj,Z in [('no month control',Z1),('month-adjusted',Z2)]:
        yr=resid(D[tg].values,Z)
        for L in range(0,15):
            x=pr.shift(L).bfill().values; xr=resid(x,Z); r=np.corrcoef(xr,yr)[0,1]; ne=n_eff(xr,yr); lo,hi=fisher_ci(r,ne); lagrows.append(dict(target=tg,adjustment=adj,lag=L,partial_corr=r,ci_lo=lo,ci_hi=hi))
LG=pd.DataFrame(lagrows); LG.to_csv(O+'precip_lag_profile.csv',index=False)
# ---- row-level regressions
d=d.reset_index(drop=True); idx=(d.Date-dates[0]).dt.days.values; iso=d.Date.dt.isocalendar(); wk=(iso.year*100+iso.week).values
for k in ['log1p_precip','cum_precip_7d','rain_day (>0.5mm)']: d[k]=V[k].values[idx]
for i,b in enumerate(labs[1:],1): d['band_'+b.split(' ')[0]]=(band.values[idx]==labs[i]).astype(float)
d['t']=idx/T; DOW=pd.get_dummies(d.Date.dt.dayofweek,drop_first=True,prefix='d').astype(float); MON=pd.get_dummies(d.Date.dt.month,drop_first=True,prefix='m').astype(float)
d['cum7z']=(d.cum_precip_7d-d.cum_precip_7d.mean())/d.cum_precip_7d.std(); d['lpz']=(d.log1p_precip-d.log1p_precip.mean())/d.log1p_precip.std()
outs={'Demand: log1p(Sold Qty)':np.log1p(d['Sold Qty']),'Price: log(MRP)':np.log(d.MRP),'Supply: log1p(Supply Qty)':np.log1p(d['Supply Qty'])}
specs={'log1p(rain) z':['lpz'],'7-day cumulative rain z':['cum7z'],'rain bands vs dry':['band_light','band_moderate','band_heavy'],'rain day (>0.5mm)':['rain_day (>0.5mm)']}
rr=[]
for on,y in outs.items():
    for sp,cols in specs.items():
        for adj in ['no month control','month-adjusted']:
            X=pd.concat([DOW,d[['t']],d[cols]]+([MON] if adj=='month-adjusted' else []),axis=1); Xw=within(X.values,d.series.values); yw=within(y.values.reshape(-1,1),d.series.values).ravel(); b,se,V_,e,G=ols_cluster(yw,Xw,wk)
            for c_ in cols:
                i=list(X.columns).index(c_); rr.append(dict(outcome=on,spec=sp,adjustment=adj,term=c_,coef=b[i],se=se[i],ci_lo=b[i]-1.96*se[i],ci_hi=b[i]+1.96*se[i],p=2*(1-stats.t.cdf(abs(b[i]/se[i]),G-1)),pct_effect=100*(np.exp(b[i])-1)))
RR=pd.DataFrame(rr); RR['q']=RR.groupby(['outcome','adjustment']).p.transform(lambda s: bh_fdr(s.values)); RR.to_csv(O+'precip_regressions.csv',index=False)
# ---- item / store heterogeneity for rain (log1p rain z + cum7 z), demand
het=[]
for level,col in [('store','Store'),('item','Item Name')]:
    for k in sorted(d[col].unique()):
        s=(d[col]==k).values
        if s.sum()<400: continue
        for adj in ['no month control','month-adjusted']:
            X=pd.concat([DOW[s],d.loc[s,['t','lpz','cum7z']]]+([MON[s]] if adj=='month-adjusted' else []),axis=1); Xw=within(X.values,d.series.values[s]); yw=within(outs['Demand: log1p(Sold Qty)'].values[s].reshape(-1,1),d.series.values[s]).ravel(); b,se,V_,e,G=ols_cluster(yw,Xw,wk[s]); cols=list(X.columns)
            F_,p_,q_=wald_F(b,V_,[cols.index('lpz'),cols.index('cum7z')],G)
            het.append(dict(level=level,name=k,adjustment=adj,b_log_rain=b[cols.index('lpz')],b_cum7=b[cols.index('cum7z')],p_joint_rain=p_,n=int(s.sum()),category=d.loc[s,'category'].iloc[0] if level=='item' else ''))
HT=pd.DataFrame(het); HT['q']=HT.groupby(['level','adjustment']).p_joint_rain.transform(lambda s: bh_fdr(s.values)); HT.to_csv(O+'precip_heterogeneity.csv',index=False)
# ---- figure
fig,axs=plt.subplots(2,3,figsize=(17,9))
for ax,adj in zip(axs[0,:2],['no month control','month-adjusted']):
    g=B[(B.target=='Demand')&(B.adjustment==adj)]; ax.bar(g.band,g['mean'],yerr=1.96*g.se,color='tab:blue',capsize=4); ax.axhline(0,color='k',lw=.5); ax.set_title(f'Demand index by rain band ({adj})\npermutation p={g.p_permutation.iloc[0]:.3f}'); ax.tick_params(axis='x',labelsize=8)
g=B[(B.target=='Price')&(B.adjustment=='no month control')]; axs[0,2].bar(g.band,g['mean'],yerr=1.96*g.se,color='tab:green',capsize=4); axs[0,2].set_title('Price index by rain band (no month control)'); axs[0,2].tick_params(axis='x',labelsize=8)
for ax,tg in zip(axs[1,:2],['Demand','Supply']):
    for adj,col in [('no month control','tab:blue'),('month-adjusted','tab:red')]:
        g=LG[(LG.target==tg)&(LG.adjustment==adj)]; ax.plot(g.lag,g.partial_corr,color=col,marker='o',label=adj); ax.fill_between(g.lag,g.ci_lo,g.ci_hi,color=col,alpha=.12)
    ax.axhline(0,color='k',lw=.5); ax.set_xlabel('precipitation lag (days)'); ax.set_title(f'{tg} index: partial correlation with lagged precipitation'); ax.legend(fontsize=8)
h=HT[(HT.level=='item')&(HT.adjustment=='no month control')].sort_values('b_log_rain'); axs[1,2].barh(h.name,h.b_log_rain,color=np.where(h.q<.05,'tab:red','lightgray')); axs[1,2].tick_params(axis='y',labelsize=4); axs[1,2].set_title('Item-level log-rain coefficient (red: FDR q<0.05, no month control)')
plt.tight_layout(); plt.savefig(O+'figs/precipitation_analysis.png',dpi=130)
pd.set_option('display.width',250)
print(C[C.variable.isin(['precip_mm','log1p_precip','cum_precip_7d','rain_day (>0.5mm)'])][['target','variable','pearson','spearman','kendall','mutual_info','partial_dow_trend','partial_dow_trend_month','q_pearson_neff','q_partial_dow_trend_month']].round(3).to_string(index=False))
print(B.round(4).to_string(index=False)); print(RR[RR.outcome.str.startswith('Demand')].round(4).to_string(index=False))
print(HT.groupby(['level','adjustment']).agg(n=('q','size'),sig=('q',lambda s:int((s<.05).sum()))))
print('sig correlations (q<.05) by type:',{c:int((C[c]<.05).sum()) for c in C.columns if c.startswith('q_')})
