"""Phase 4a (Paper 2 style: statistics BEFORE ML). Unit of analysis = DATE (n=974), because weather is identical across all rows of a date.
Outcomes: relative demand index, relative price index, relative supply index (all series-demeaned so the changing item mix does not drive results)."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from stats_utils import *
from config import O
df=pd.read_pickle(O+'clean.pkl'); W=pd.read_pickle(O+'weather_daily.pkl')
d=df[df['Sold Qty']>=0].copy()
d['y_dem']=np.log1p(d['Sold Qty']); d['y_mrp']=np.log(d['MRP']); d['y_sup']=np.log1p(d['Supply Qty'])
for c in ['y_dem','y_mrp','y_sup']: d[c+'_r']=d[c]-d.groupby('series')[c].transform('mean')
D=d.groupby('Date')[['y_dem_r','y_mrp_r','y_sup_r']].mean().rename(columns={'y_dem_r':'Demand index (log1p Sold, series-demeaned)','y_mrp_r':'Price index (log MRP, series-demeaned)','y_sup_r':'Supply index (log1p Supply, series-demeaned)'})
D=D.reindex(W.index)
dow=pd.get_dummies(W.index.dayofweek,drop_first=True).astype(float).values; t=np.arange(len(W))/len(W)
mon=pd.get_dummies(W.index.month,drop_first=True).astype(float).values
def resid(v,Z): Z=np.column_stack([np.ones(len(Z)),Z]); return v-Z@np.linalg.lstsq(Z,v,rcond=None)[0]
Z1=np.column_stack([dow,t]); Z2=np.column_stack([dow,t,mon])
rows=[]
for tname in D.columns:
    y=D[tname].values
    mi=mutual_info_regression(W.values,y,random_state=0,n_neighbors=5)
    for j,wv in enumerate(W.columns):
        x=W[wv].values; n=len(x)
        pr,pp=stats.pearsonr(x,y); sr,sp=stats.spearmanr(x,y); kr,kp=stats.kendalltau(x,y)
        ne=n_eff(x,y); lo,hi=fisher_ci(pr,ne)
        pc1=np.corrcoef(resid(x,Z1),resid(y,Z1))[0,1]; pc2=np.corrcoef(resid(x,Z2),resid(y,Z2))[0,1]
        # p for partial corr, effective df adjusted for autocorrelation of residuals
        ne1=n_eff(resid(x,Z1),resid(y,Z1)); ne2=n_eff(resid(x,Z2),resid(y,Z2))
        pp1=2*(1-stats.t.cdf(abs(pc1)*np.sqrt((ne1-2-Z1.shape[1])/(1-pc1**2)),ne1-2-Z1.shape[1]))
        pp2=2*(1-stats.t.cdf(abs(pc2)*np.sqrt(max(ne2-2-Z2.shape[1],3)/(1-pc2**2)),max(ne2-2-Z2.shape[1],3)))
        pp_adj=2*(1-stats.t.cdf(abs(pr)*np.sqrt((ne-2)/(1-pr**2)),ne-2))
        rows.append(dict(target=tname,weather=wv,pearson=pr,pearson_CI_lo=lo,pearson_CI_hi=hi,p_pearson_naive=pp,p_pearson_neff=pp_adj,spearman=sr,p_spearman=sp,kendall=kr,p_kendall=kp,
                         mutual_info=mi[j],partial_r_dow_trend=pc1,p_partial1=pp1,partial_r_dow_trend_month=pc2,p_partial2=pp2,r_squared=pr**2,n=n,n_eff=round(ne,1)))
R=pd.DataFrame(rows)
for pc in ['p_pearson_neff','p_spearman','p_kendall','p_partial1','p_partial2']:
    R['q_'+pc[2:]]=R.groupby('target')[pc].transform(lambda s: bh_fdr(s.values))
R.to_csv(O+'weather_correlations.csv',index=False)
# Supplementary: weather vs raw Sold at the ITEM level aggregated is in hierarchical_regression.py
fig,axs=plt.subplots(1,3,figsize=(17,5.2))
for ax,tn in zip(axs,D.columns):
    s=R[R.target==tn].set_index('weather')[['pearson','spearman','partial_r_dow_trend','partial_r_dow_trend_month']]
    im=ax.imshow(s.values,cmap='RdBu_r',vmin=-.5,vmax=.5,aspect='auto'); ax.set_xticks(range(4)); ax.set_xticklabels(['Pearson','Spearman','Partial\n(dow,trend)','Partial\n(+month)'],fontsize=8)
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index,fontsize=8); ax.set_title(tn.split(' (')[0],fontsize=10)
    for i in range(s.shape[0]):
        for j in range(4): ax.text(j,i,f'{s.values[i,j]:.2f}',ha='center',va='center',fontsize=7)
fig.colorbar(im,ax=axs,shrink=.8); plt.savefig(O+'figs/weather_correlation_heatmap.png',dpi=140,bbox_inches='tight')
pd.set_option('display.width',250)
for tn in D.columns:
    s=R[R.target==tn].sort_values('p_pearson_neff')[['weather','pearson','pearson_CI_lo','pearson_CI_hi','spearman','kendall','mutual_info','partial_r_dow_trend','partial_r_dow_trend_month','q_pearson_neff','q_partial2']].round(3)
    print('\n',tn); print(s.head(8).to_string(index=False))
print('\nsignificant (q<0.05) counts:',{c:int((R[c]<0.05).sum()) for c in R.columns if c.startswith('q_')})
