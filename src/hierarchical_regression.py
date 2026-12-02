"""Phase 4b: hierarchical (nested) regressions with series fixed effects and week-clustered SEs (substitute for multilevel models;
statsmodels was not used). Weather is date-level => repeated rows are NOT independent => cluster by ISO week."""
import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from stats_utils import *
from config import O
df=pd.read_pickle(O+'clean.pkl'); W=pd.read_pickle(O+'weather_daily.pkl')
d=df[df['Sold Qty']>=0].reset_index(drop=True)
Wz=pd.DataFrame({'T':W.temp_avg,'H':W.humidity,'P':np.log1p(W.precip),'Wd':W.wind}); mu,sd=Wz.mean(),Wz.std(); Wz=(Wz-mu)/sd
Wz['T2']=Wz['T']**2; Wz['H2']=Wz['H']**2
json.dump({'mean':mu.to_dict(),'sd':sd.to_dict()},open(O+'weather_standardisation.json','w'))
dt=pd.to_datetime(d.Date); idx=(dt-W.index[0]).dt.days.values
for c in Wz.columns: d[c]=Wz[c].values[idx]
d['t']=idx/len(W); d['dow']=dt.dt.dayofweek; d['month']=dt.dt.month
iso=dt.dt.isocalendar(); d['wk']=(iso.year*100+iso.week).values
DOW=pd.get_dummies(d.dow,prefix='dow',drop_first=True).astype(float); MON=pd.get_dummies(d.month,prefix='m',drop_first=True).astype(float)
outcomes={'Demand: log1p(Sold Qty)':np.log1p(d['Sold Qty']),'Price: log(MRP)':np.log(d['MRP']),'Supply: log1p(Supply Qty)':np.log1p(d['Supply Qty'])}
LIN=['T','H','P','Wd']; QUAD=['T2','H2']
stores=sorted(d.Store.unique()); cats=sorted(d.category.unique())
def design(parts):
    return pd.concat(parts,axis=1)
def fit(y,X,groups_fe,wk):
    Xw=within(X.values,groups_fe); yw=within(y.values.reshape(-1,1),groups_fe).ravel()
    b,se,V,e,G=ols_cluster(yw,Xw,wk); r2=1-(e@e)/(yw@yw); return b,se,V,r2,list(X.columns),G,len(yw)
res_rows=[]; coef_tabs={}
for oname,y in outcomes.items():
    base=design([DOW,d[['t']]]); S=d.series.values; wk=d.wk.values
    inter_store=pd.concat([d[v].mul((d.Store==s).astype(float)).rename(f'{v}x{s}') for s in stores[1:] for v in LIN+['T2']],axis=1)
    inter_cat=pd.concat([d[v].mul((d.category==c).astype(float)).rename(f'{v}x{c}') for c in cats[1:] for v in LIN+['T2']],axis=1)
    specs={'M0 controls (FE, dow, trend)':base,'M1 + linear weather':design([base,d[LIN]]),'M2 + quadratic (T2,H2)':design([base,d[LIN+QUAD]]),
           'M3 + store x weather':design([base,d[LIN+QUAD],inter_store]),'M4 + category x weather':design([base,d[LIN+QUAD],inter_store,inter_cat]),
           'M5 = M2 + month dummies (seasonal control)':design([base,d[LIN+QUAD],MON])}
    prev=None; fits={}
    for name,X in specs.items():
        b,se,V,r2,cols,G,n=fit(y,X,S,wk); fits[name]=(b,se,V,r2,cols,G)
        row=dict(outcome=oname,model=name,n=n,clusters=G,within_R2=r2,n_params=len(cols))
        def wald(prefixes):
            ii=[i for i,c in enumerate(cols) if any(c==p or c.startswith(p+'x') for p in prefixes)]
            return wald_F(b,V,ii,G) if ii else (np.nan,np.nan,0)
        if name.startswith('M1'): F,p,q=wald(LIN)
        elif name.startswith('M2'): F,p,q=wald(QUAD)
        elif name.startswith('M3'): F,p,q=wald([f'{v}x{s}' for s in stores[1:] for v in LIN+['T2']])
        elif name.startswith('M4'): F,p,q=wald([f'{v}x{c}' for c in cats[1:] for v in LIN+['T2']])
        elif name.startswith('M5'): F,p,q=wald(LIN+QUAD)
        else: F,p,q=np.nan,np.nan,0
        row.update(increment_test='added block' if q else '',F=F,df1=q,p_value=p); res_rows.append(row)
    for nm in ['M2 + quadratic (T2,H2)','M5 = M2 + month dummies (seasonal control)']:
        b,se,V,r2,cols,G=fits[nm]; tb=pd.DataFrame({'coef':b,'se':se,'t':b/se,'p':2*(1-stats.t.cdf(abs(b/se),G-1))},index=cols)
        tb['ci_lo']=tb.coef-stats.t.ppf(.975,G-1)*tb.se; tb['ci_hi']=tb.coef+stats.t.ppf(.975,G-1)*tb.se
        coef_tabs[(oname,nm)]=tb.loc[LIN+QUAD]
M=pd.DataFrame(res_rows); M.to_csv(O+'hierarchical_model_comparison.csv',index=False)
pd.set_option('display.width',250); print(M.round(4).to_string(index=False))
CT=pd.concat({f'{k[0]} | {k[1][:2]}':v for k,v in coef_tabs.items()}); CT.to_csv(O+'hierarchical_weather_coefficients.csv'); print(CT.round(4).to_string())
# ---------- per-store and per-item regressions (the heterogeneity analysis) ----------
def sub_reg(sel,y,with_month):
    X=design([DOW[sel],d.loc[sel,['t']],d.loc[sel,LIN+QUAD]]+([MON[sel]] if with_month else []))
    Xw=within(X.values,d.series[sel].values); yw=within(y[sel].values.reshape(-1,1),d.series[sel].values).ravel()
    b,se,V,e,G=ols_cluster(yw,Xw,d.wk[sel].values); cols=list(X.columns); wi=[cols.index(c) for c in LIN+QUAD]
    F,p,q=wald_F(b,V,wi,G); Fq,pq,_=wald_F(b,V,[cols.index('T2'),cols.index('H2')],G)
    return b,se,V,cols,G,F,p,Fq,pq,len(yw)
y=outcomes['Demand: log1p(Sold Qty)']
def turning(b,V,cols):
    i1,i2=cols.index('T'),cols.index('T2'); b1,b2=b[i1],b[i2]
    if abs(b2)<1e-9: return np.nan,np.nan,np.nan
    tp=-b1/(2*b2); g=np.array([-1/(2*b2),b1/(2*b2**2)]); v=g@V[np.ix_([i1,i2],[i1,i2])]@g
    tpC=tp*sd['T']+mu['T']; se=np.sqrt(max(v,0))*sd['T']; return tpC,tpC-1.96*se,tpC+1.96*se
for level,keycol in [('store','Store'),('item','Item Name')]:
    rows=[]
    for k in sorted(d[keycol].unique()):
        sel=(d[keycol]==k).values
        if sel.sum()<400: continue
        out={}
        for mn,wm in [('noMonth',False),('withMonth',True)]:
            b,se,V,cols,G,F,p,Fq,pq,n=sub_reg(sel,y,wm); out[mn]=(b,se,V,cols,G,F,p,Fq,pq,n)
        b,se,V,cols,G,F,p,Fq,pq,n=out['noMonth']; tp,tlo,thi=turning(b,V,cols)
        r=dict(**{level:k},n=n,joint_weather_F=F,p_joint=p,p_nonlinear=pq,b_T=b[cols.index('T')],p_T=2*(1-stats.t.cdf(abs(b[cols.index('T')]/se[cols.index('T')]),G-1)),
               b_T2=b[cols.index('T2')],b_H=b[cols.index('H')],b_P=b[cols.index('P')],b_Wd=b[cols.index('Wd')],turning_temp_C=tp,turning_lo=tlo,turning_hi=thi,
               p_joint_withMonth=out['withMonth'][6],p_nonlinear_withMonth=out['withMonth'][8])
        if level=='item': r['category']=d.loc[sel,'category'].iloc[0]
        rows.append(r)
    R=pd.DataFrame(rows)
    for c in ['p_joint','p_nonlinear','p_joint_withMonth','p_nonlinear_withMonth']: R['q_'+c[2:]]=bh_fdr(R[c].values)
    R.to_csv(O+f'weather_effects_by_{level}.csv',index=False)
    print(f'\n{level}: n={len(R)}; sig joint weather (q<.05) no-month={int((R.q_joint<.05).sum())}, with-month={int((R.q_joint_withMonth<.05).sum())}; sig nonlinear no-month={int((R.q_nonlinear<.05).sum())}, with-month={int((R.q_nonlinear_withMonth<.05).sum())}')
    print(R.sort_values('p_joint').head(8)[[level,'b_T','b_T2','p_joint','q_joint','p_joint_withMonth','q_joint_withMonth','turning_temp_C']].round(4).to_string(index=False))
R=pd.read_csv(O+'weather_effects_by_item.csv').sort_values('b_T')
fig,ax=plt.subplots(figsize=(7,11)); ax.barh(R['item'],R.b_T,color=np.where(R.q_joint<.05,'tab:red','lightgray')); ax.set_xlabel('Effect of +1 SD temperature on log1p(Sold) (linear term at mean; quadratic present)'); ax.set_title('Item-level temperature response (red = joint weather effect, FDR q<0.05, no month control)'); plt.tight_layout(); plt.savefig(O+'figs/item_temperature_effects.png',dpi=130)
