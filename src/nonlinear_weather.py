"""Phase 5: nonlinear weather effects (Paper 2 inspired: quadratic terms, thresholds, heterogeneity).
- GAM-style effect curves: penalised cubic regression splines (pygam unavailable) on the DATE-level residual demand, block-bootstrap bands (week blocks).
- Threshold discovery: depth-1 regression trees (stumps); significance by circular-shift permutation, which keeps weather autocorrelation intact.
- Everything is shown WITHOUT and WITH month-of-year adjustment because weather is confounded with season."""
import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.preprocessing import SplineTransformer
from sklearn.linear_model import Ridge
from stats_utils import bh_fdr
from config import O; rng=np.random.default_rng(42)
df=pd.read_pickle(O+'clean.pkl'); W=pd.read_pickle(O+'weather_daily.pkl')
W=W.assign(log_precip=np.log1p(W.precip),precip_cum7=W.precip.rolling(7,min_periods=1).sum(),temp_range=W.temp_max-W.temp_min)
d=df[df['Sold Qty']>=0].copy(); d['y']=np.log1p(d['Sold Qty']); d['y']-=d.groupby('series')['y'].transform('mean')
dates=W.index; T=len(dates)
dow=pd.get_dummies(dates.dayofweek,drop_first=True).astype(float).values; tr=np.arange(T)/T; mon=pd.get_dummies(dates.month,drop_first=True).astype(float).values
Z0=np.column_stack([np.ones(T),dow,tr]); Z1=np.column_stack([Z0,mon])
def resid(v,Z): return v-Z@np.linalg.lstsq(Z,v,rcond=None)[0]
def date_resid(sub,Z):
    s=sub.groupby('Date')['y'].mean().reindex(dates); ok=s.notna().values
    r=np.full(T,np.nan); r[ok]=resid(s.values[ok],Z[ok]); return r
def stump(x,y,minleaf=40):
    o=np.argsort(x); xs,ys=x[o],y[o]; cs=np.cumsum(ys); n=len(ys); tot=cs[-1]; k=np.arange(1,n)
    left=cs[:-1]; right=tot-left; nl=k; nr=n-k
    gain=left**2/nl+right**2/nr-tot**2/n; valid=(nl>=minleaf)&(nr>=minleaf)&(xs[:-1]<xs[1:])
    if not valid.any(): return np.nan,0.0,np.nan,np.nan
    g=np.where(valid,gain,-np.inf); i=int(np.argmax(g)); sst=((ys-ys.mean())**2).sum()
    return (xs[i]+xs[i+1])/2,g[i]/sst,left[i]/nl[i],right[i]/nr[i]
def perm_p(x,y,nperm=300):
    ok=~np.isnan(y); x,y=x[ok],y[ok]; _,g0,_,_=stump(x,y); cnt=0
    for _ in range(nperm):
        sh=rng.integers(30,len(x)-30); g=stump(np.roll(x,sh),y)[1]; cnt+=g>=g0
    return (cnt+1)/(nperm+1)
def spline_fit(x,y,n_knots=5,alpha=1.0):
    ok=~np.isnan(y); st=SplineTransformer(n_knots=n_knots,degree=3,knots='quantile',include_bias=False); B=st.fit_transform(x[ok,None])
    m=Ridge(alpha=alpha).fit(B,y[ok]); return st,m,ok
def curve(x,y,grid,nboot=200):
    st,m,ok=spline_fit(x,y); fit=m.predict(st.transform(grid[:,None])); fit-=fit.mean()
    wk=(dates.year*100+dates.isocalendar().week.values); blocks=pd.Series(np.arange(T)).groupby(wk).apply(list).tolist(); bs=[]
    for _ in range(nboot):
        pick=rng.integers(0,len(blocks),len(blocks)); ii=np.concatenate([blocks[j] for j in pick]); xs,ys=x[ii],y[ii]; ok2=~np.isnan(ys)
        s2=SplineTransformer(n_knots=5,degree=3,knots='quantile',include_bias=False); B=s2.fit_transform(xs[ok2,None]); m2=Ridge(alpha=1.0).fit(B,ys[ok2]); f=m2.predict(s2.transform(grid[:,None])); bs.append(f-f.mean())
    bs=np.array(bs); return fit,np.percentile(bs,2.5,0),np.percentile(bs,97.5,0)
def nonlin_test(x,y,nperm=200):
    ok=~np.isnan(y); xo,yo=x[ok],y[ok]
    def gain(xv):
        st=SplineTransformer(n_knots=5,degree=3,knots='quantile',include_bias=False); B=st.fit_transform(xv[:,None]); Bl=np.column_stack([np.ones(len(xv)),xv])
        r1=yo-Bl@np.linalg.lstsq(Bl,yo,rcond=None)[0]; Bs=np.column_stack([np.ones(len(xv)),B]); r2=yo-Bs@np.linalg.lstsq(Bs,yo,rcond=None)[0]; return (r1@r1-r2@r2)/(yo@yo)
    g0=gain(xo); gs=[gain(np.roll(xo,rng.integers(30,len(xo)-30))) for _ in range(nperm)]; return g0,(1+sum(g>=g0 for g in gs))/(nperm+1)
Y={'no month control':date_resid(d,Z0),'month-adjusted':date_resid(d,Z1)}
VARS=['temp_avg','humidity','log_precip','precip_cum7','cloud','sun_hours','pressure','wind','temp_range']
rows=[]; fig,axs=plt.subplots(3,3,figsize=(15,11))
for ax,v in zip(axs.ravel(),VARS):
    x=W[v].values.astype(float); grid=np.linspace(np.percentile(x,2),np.percentile(x,98),60)
    for lab,col in zip(Y,['tab:blue','tab:red']):
        y=Y[lab]; f,lo,hi=curve(x,y,grid); ax.plot(grid,f,color=col,label=lab); ax.fill_between(grid,lo,hi,color=col,alpha=.15)
        g,p=nonlin_test(x,y); th,gain,ml,mr=stump(x[~np.isnan(y)],y[~np.isnan(y)]); pt=perm_p(x,y)
        rows.append(dict(variable=v,adjustment=lab,spline_vs_linear_R2gain=g,p_nonlinearity_permutation=p,threshold=th,threshold_R2=gain,mean_resid_below=ml,mean_resid_above=mr,p_threshold_permutation=pt,
                         linear_corr=np.corrcoef(x[~np.isnan(y)],y[~np.isnan(y)])[0,1]))
    ax.axhline(0,color='gray',lw=.5); ax.set_title(v); ax.set_ylabel('effect on demand index (log1p)'); 
axs[0,0].legend(fontsize=8); plt.suptitle('GAM-style spline effect curves with 95% week-block-bootstrap bands'); plt.tight_layout(); plt.savefig(O+'figs/nonlinear_weather_curves.png',dpi=130)
N=pd.DataFrame(rows)
for c in ['p_nonlinearity_permutation','p_threshold_permutation']: N['q_'+c[2:]]=N.groupby('adjustment')[c].transform(lambda s: bh_fdr(s.values))
N.to_csv(O+'nonlinear_weather_overall.csv',index=False); pd.set_option('display.width',250); print(N.round(4).to_string(index=False))
# precipitation categories (mm/day) -- residual demand by rain band
bins=[-.1,0.05,5,20,200]; lab=['dry (<=0.05)','light (0.05-5)','moderate (5-20)','heavy (>20)']; rc=pd.cut(W.precip,bins,labels=lab)
pr=[]
for k,y in Y.items():
    t=pd.DataFrame({'y':y,'band':rc.values}).dropna(); g=t.groupby('band',observed=True)['y'].agg(['mean','count','std']); g['se']=g['std']/np.sqrt(g['count']); g['adj']=k; pr.append(g.reset_index())
pd.concat(pr).to_csv(O+'rainfall_category_effects.csv',index=False); print(pd.concat(pr).round(4).to_string(index=False))
# ---------- item- and store-specific temperature thresholds ----------
out=[]
for level,col in [('store','Store'),('item','Item Name')]:
    for k,sub in d.groupby(col):
        if len(sub)<400: continue
        for lab,Z in [('no month control',Z0),('month-adjusted',Z1)]:
            y=date_resid(sub,Z); ok=~np.isnan(y)
            if ok.sum()<150: continue
            th,gain,ml,mr=stump(W.temp_avg.values[ok],y[ok]); p=perm_p(W.temp_avg.values,y,200)
            out.append(dict(level=level,name=k,adjustment=lab,temp_threshold_C=th,R2_gain=gain,mean_below=ml,mean_above=mr,diff=mr-ml,p_perm=p,category=sub.category.iloc[0] if level=='item' else ''))
Th=pd.DataFrame(out); Th['q']=Th.groupby(['level','adjustment'])['p_perm'].transform(lambda s: bh_fdr(s.values)); Th.to_csv(O+'temperature_thresholds_by_store_item.csv',index=False)
print(Th.groupby(['level','adjustment']).agg(n=('q','size'),sig=('q',lambda s:int((s<.05).sum()))).to_string())
print(Th[(Th.level=='item')&(Th.adjustment=='month-adjusted')].sort_values('p_perm').head(8)[['name','temp_threshold_C','mean_below','mean_above','R2_gain','p_perm','q']].round(4).to_string(index=False))
print(Th[Th.level=='store'].round(3).to_string(index=False))
