"""Side-by-side analysis of the two price representations: weather-price statistics, price-demand relationship, store/item benefit, weather contribution in demand, summary."""
import numpy as np, pandas as pd, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from stats_utils import *
from price_representation import *
rng=np.random.default_rng(8); cfg=json.load(open(O+'price_trend_config.json')); B=Base(); rep=PriceRep(B,cfg['method']); df=B.df.copy(); W=B.W; dates=B.dates; T=B.T
df['L']=rep.L[df.si.values,df.ti.values]; df['D']=df.MRP-df.L; df['c']=rep.c[df.si.values]; df['P']=df.D+df.c; df['Ls']=df.L
d=df[df['Sold Qty']>=0].copy(); d=d[d.L.notna()].reset_index(drop=True)
# ---------- 1. weather vs price: actual index vs detrended index (date level) ----------
d['lm']=np.log(d.MRP); d['idx_actual']=d.lm-d.groupby('series').lm.transform('mean')
d['idx_dt']=(d.D-d.groupby('series').D.transform('mean'))/d.groupby('series').L.transform('mean')   # series-demeaned detrended price, scaled by mean trend level
I=d.groupby('Date')[['idx_actual','idx_dt']].mean().reindex(dates)
dow=pd.get_dummies(dates.dayofweek,drop_first=True).astype(float).values; tt=np.arange(T)/T; mon=pd.get_dummies(dates.month,drop_first=True).astype(float).values
Z1=np.column_stack([dow,tt]); Z2=np.column_stack([dow,tt,mon])
def resid(v,Z): Z=np.column_stack([np.ones(len(Z)),Z]); return v-Z@np.linalg.lstsq(Z,v,rcond=None)[0]
rows=[]
for nm,col in [('Actual price index (log MRP, series-demeaned)','idx_actual'),('Positive adjusted detrended price index (series-demeaned detrended price / mean trend)','idx_dt')]:
    ok=I[col].notna().values; y=I[col].values
    for v in W.columns:
        x=W[v].values; r,_=stats.pearsonr(x[ok],y[ok]); sr=stats.spearmanr(x[ok],y[ok])[0]; ne=n_eff(x[ok],y[ok]); p=2*(1-stats.t.cdf(abs(r)*np.sqrt((ne-2)/(1-r**2)),ne-2)); row=dict(representation=nm,weather=v,pearson=r,spearman=sr,p_neff=p)
        for k,Z in [('partial_dow_trend',Z1),('partial_dow_trend_month',Z2)]:
            xr,yr=resid(x[ok],Z[ok]),resid(y[ok],Z[ok]); pr=np.corrcoef(xr,yr)[0,1]; ne2=n_eff(xr,yr); df_=max(ne2-2-Z.shape[1],3); row[k]=pr; row['p_'+k]=2*(1-stats.t.cdf(abs(pr)*np.sqrt(df_/(1-pr**2)),df_))
        rows.append(row)
WP=pd.DataFrame(rows)
for c in ['p_neff','p_partial_dow_trend','p_partial_dow_trend_month']: WP['q_'+c[2:]]=WP.groupby('representation')[c].transform(lambda s: bh_fdr(s.values))
WP.to_csv(O+'weather_price_actual_vs_detrended.csv',index=False)
sumw=WP.groupby('representation').agg(n_vars=('weather','size'),sig_raw=('q_neff',lambda s:int((s<.05).sum())),sig_partial_dow_trend=('q_partial_dow_trend',lambda s:int((s<.05).sum())),sig_partial_month=('q_partial_dow_trend_month',lambda s:int((s<.05).sum())),max_abs_pearson=('pearson',lambda s:s.abs().max()),max_abs_partial_month=('partial_dow_trend_month',lambda s:s.abs().max())).reset_index(); sumw.to_csv(O+'weather_price_identification_summary.csv',index=False); print(sumw.round(3).to_string(index=False))
# ---------- 2. price-demand relationship under both representations ----------
d['T']=((W.temp_avg.values-W.temp_avg.mean())/W.temp_avg.std())[d.ti.values]; d['H']=((W.humidity.values-W.humidity.mean())/W.humidity.std())[d.ti.values]; d['Pz']=((np.log1p(W.precip.values)-np.log1p(W.precip).mean())/np.log1p(W.precip).std())[d.ti.values]; d['t']=d.ti/T
iso=d.Date.dt.isocalendar(); d['wk']=(iso.year*100+iso.week).values; DOW=pd.get_dummies(d.Date.dt.dayofweek,drop_first=True,prefix='d').astype(float)
s=(d['Sold Qty']>0).values; y=np.log(d['Sold Qty'].clip(lower=1).values)
d['logMRP']=np.log(d.MRP); d['MRPz']=(d.MRP-d.groupby('series').MRP.transform('mean'))/d.groupby('series').MRP.transform('std').replace(0,np.nan); d['Lz']=(d.L-d.groupby('series').L.transform('mean'))/d.groupby('series').L.transform('std').replace(0,np.nan); d['Dz']=(d.D-d.groupby('series').D.transform('mean'))/d.groupby('series').D.transform('std').replace(0,np.nan)
d['logP']=np.log(d.P.where(d.P>0))
specs=[('A  Actual: log MRP  (elasticity-type association)',['logMRP']),('A2 Actual: MRP in rupees (semi-elasticity per Rs)',['MRP']),('B1 Detrended: P in rupees (semi-elasticity per Rs of detrended price)',['P']),
       ('B2 Detrended: log P (association with log of the shifted price; NOT an elasticity of MRP)',['logP']),('C  Decomposition, standardised: trend level Lz and detrended Dz together',['Lz','Dz']),('C0 Actual standardised MRPz (same units as C)',['MRPz'])]
def fit(sel,cols,fe='series'):
    X=pd.concat([d.loc[sel,cols+['t','T','H','Pz']],DOW[sel]],axis=1); good=X.notna().all(axis=1).values; X=X[good]; yy=y[sel][good]; g=d.loc[sel,fe].values[good]; wk=d.wk.values[sel][good]
    Xw=within(X.values,g); yw=within(yy.reshape(-1,1),g).ravel(); b,se,V,e,G=ols_cluster(yw,Xw,wk); return b,se,G,int(good.sum()),1-(e@e)/(yw@yw)
R=[]
for nm,cols in specs:
    b,se,G,n,r2=fit(s,cols)
    for i,c in enumerate(cols): R.append(dict(spec=nm,term=c,coef=b[i],se=se[i],ci_lo=b[i]-1.96*se[i],ci_hi=b[i]+1.96*se[i],p=2*(1-stats.t.cdf(abs(b[i]/se[i]),G-1)),n=n,within_R2=r2))
PD=pd.DataFrame(R); PD.to_csv(O+'price_demand_actual_vs_detrended.csv',index=False); print(PD.round(4).to_string(index=False))
lv=[]
for level,col in [('store','Store'),('item','Item Name')]:
    for k in sorted(d[col].unique()):
        sel=s&(d[col]==k).values
        if sel.sum()<300: continue
        for lab,cols in [('A log MRP',['logMRP']),('B1 detrended P',['P'])]:
            try: b,se,G,n,r2=fit(sel,cols); lv.append(dict(level=level,name=k,spec=lab,coef=b[0],se=se[0],p=2*(1-stats.t.cdf(abs(b[0]/se[0]),G-1))))
            except Exception: pass
LV=pd.DataFrame(lv); LV['q']=LV.groupby(['level','spec']).p.transform(lambda s_: bh_fdr(s_.values)); LV.to_csv(O+'price_demand_by_store_item_actual_vs_detrended.csv',index=False); print(LV.groupby(['level','spec']).agg(n=('q','size'),sig_neg=('q',lambda x:0)).head(0))
for (lv_,sp),g in LV.groupby(['level','spec']): print(lv_,sp,'n',len(g),'sig negative',int(((g.coef<0)&(g.q<.05)).sum()),'sig positive',int(((g.coef>0)&(g.q<.05)).sum()))
# ---------- 3. price accuracy per store/item: actual vs detrended on identical rows ----------
tab=[]
for h in HZ:
    A=pd.read_pickle(O+f'price_predictions_h{h}.pkl'); Dm=pd.read_pickle(O+f'price_dt_predictions_h{h}.pkl'); mA=pd.read_csv(O+'price_representation_comparison.csv'); 
    Av=A[A.split=='validation']; Dv=Dm[(Dm.split=='validation')&Dm.evaluable]; ca=min([c for c in A.columns if c.startswith('pred_') or c.startswith('bl_')],key=lambda c:np.abs(Av[c]-Av.y_mrp).mean()); cd=min([c for c in Dm.columns if c.startswith('pred_') or c.startswith('bl_')],key=lambda c:np.abs(Dv[c]-Dv.y_mrp).mean())
    At=A[A.split=='test'].merge(Dm[(Dm.split=='test')&Dm.evaluable][['date','series_id',cd]].rename(columns={cd:'dt_pred'}),on=['date','series_id']); At['ea']=(At[ca]-At.y_mrp).abs(); At['ed']=(At.dt_pred-At.y_mrp).abs()
    for lvl in ['store','item']:
        g=At.groupby(lvl).agg(n=('ea','size'),MAE_actual_mode=('ea','mean'),MAE_detrended_mode=('ed','mean'),sum_y=('y_mrp','sum')); g['MAE_difference_Rs']=g.MAE_actual_mode-g.MAE_detrended_mode; g['improvement_pct']=np.where(g.MAE_actual_mode>0,(g.MAE_actual_mode-g.MAE_detrended_mode)/g.MAE_actual_mode.where(g.MAE_actual_mode>0)*100,np.nan); g['horizon']=h; g['level']=lvl; g['actual_model']=ca; g['detrended_model']=cd; tab.append(g.reset_index().rename(columns={lvl:'group'}))
PA=pd.concat(tab); PA.to_csv(O+'price_accuracy_by_store_item_actual_vs_detrended.csv',index=False)
for h in HZ: g=PA[(PA.level=='item')&(PA.horizon==h)]; print('h',h,'items where detrended better:',int((g.improvement_pct>0).sum()),'of',len(g),'| stores:',PA[(PA.level=="store")&(PA.horizon==h)].improvement_pct.round(1).tolist())
# ---------- 4. demand: representation, trend features, weather contribution ----------
dm=pd.read_csv(O+'demand_price_mode_comparison.csv'); print(dm.pivot_table(index=['variant','price_input'],columns='horizon',values='WAPE').round(2).to_string())
wc=[]
for h in HZ:
    P=pd.read_pickle(O+f'demand_price_mode_preds_h{h}.pkl'); Ab=pd.read_pickle(O+f'ablation_predictions_h{h}.pkl'); P=P.merge(Ab[['date','store','item','origin|A','origin|D']],on=['date','store','item'],how='inner')
    wk=(pd.to_datetime(P.date).dt.isocalendar().year*100+pd.to_datetime(P.date).dt.isocalendar().week).values; uw=np.unique(wk); wi=np.searchsorted(uw,wk)
    def agg(v): M=np.zeros(len(uw)); np.add.at(M,wi,v); return M
    yab=agg(np.abs(P.y_sold.values)); 
    def imp(p0,p1,nb=300):
        e0=agg(np.abs(p0-P.y_sold.values)); e1=agg(np.abs(p1-P.y_sold.values)); cnt=np.array([np.bincount(rng.integers(0,len(uw),len(uw)),minlength=len(uw)) for _ in range(nb)]); dd=(cnt@e0-cnt@e1)/(cnt@yab)*100; return (e0.sum()-e1.sum())/yab.sum()*100,np.percentile(dd,2.5),np.percentile(dd,97.5)
    for lab,p0,p1 in [('Actual price (hist only): no weather -> nonlinear weather',P['origin|A'].values,P['origin|D'].values),('Detrended (hist+trend): no weather -> nonlinear weather',P['B3n Detrended: hist + trend, NO weather|none'].values,P['B3 Detrended: hist + trend (no planned price)|none'].values)]:
        v,lo,hi=imp(p0,p1); wc.append(dict(horizon=h,comparison=lab,WAPE_improvement_pts=v,CI95_lo=lo,CI95_hi=hi,significant=bool(lo>0 or hi<0)))
WC=pd.DataFrame(wc); WC.to_csv(O+'weather_contribution_actual_vs_detrended.csv',index=False); print(WC.round(3).to_string(index=False))
# store / item demand benefit (predicted-price flows and hist-only)
bt=[]
for h in HZ:
    P=pd.read_pickle(O+f'demand_price_mode_preds_h{h}.pkl'); cols=[c for c in P.columns if '|' in c]; pa=[c for c in cols if c.startswith('A1') and 'predicted' in c][0]; pb=[c for c in cols if c.startswith('B1') and 'predicted' in c][0]; a0=[c for c in cols if c.startswith('A0')][0]; b3=[c for c in cols if c.startswith('B3 ')][0]
    for lvl in ['store','item']:
        for (lab,c0,c1) in [('planned price (predicted): Actual A1 vs Detrended B1',pa,pb),('history only: Actual A0 vs Detrended B3',a0,b3)]:
            g=P.groupby(lvl).apply(lambda x:pd.Series(dict(n=len(x),WAPE_actual=np.abs(x[c0]-x.y_sold).sum()/x.y_sold.abs().sum()*100,WAPE_detrended=np.abs(x[c1]-x.y_sold).sum()/x.y_sold.abs().sum()*100))); g['improvement_pts']=g.WAPE_actual-g.WAPE_detrended; g['horizon']=h; g['level']=lvl; g['comparison']=lab; bt.append(g.reset_index().rename(columns={lvl:'group'}))
BT=pd.concat(bt); BT.to_csv(O+'demand_by_store_item_actual_vs_detrended.csv',index=False)
for h in HZ:
    for lab in BT.comparison.unique(): g=BT[(BT.level=='item')&(BT.horizon==h)&(BT.comparison==lab)]; print('h',h,lab,'items better with detrended:',int((g.improvement_pts>0).sum()),'/',len(g))

# ---------- 5. paired week-block bootstrap tests for the key demand comparisons (positive = second model better) ----------
pt=[]
def paired(h,c0,c1,label,nb=400):
    P=pd.read_pickle(O+f'demand_price_mode_preds_h{h}.pkl'); k0=[c for c in P.columns if c.startswith(c0)]; k1=[c for c in P.columns if c.startswith(c1)]
    if not k0 or not k1: return
    k0,k1=k0[0],k1[0]; wk=(pd.to_datetime(P.date).dt.isocalendar().year*100+pd.to_datetime(P.date).dt.isocalendar().week).values; uw=np.unique(wk); wi=np.searchsorted(uw,wk)
    def agg(v): M=np.zeros(len(uw)); np.add.at(M,wi,v); return M
    yab=agg(np.abs(P.y_sold.values)); e0=agg(np.abs(P[k0].values-P.y_sold.values)); e1=agg(np.abs(P[k1].values-P.y_sold.values)); cnt=np.array([np.bincount(rng.integers(0,len(uw),len(uw)),minlength=len(uw)) for _ in range(nb)]); dd=(cnt@e0-cnt@e1)/(cnt@yab)*100
    pt.append(dict(horizon=h,comparison=label,model_0=k0,model_1=k1,WAPE_improvement_pts=(e0.sum()-e1.sum())/yab.sum()*100,CI95_lo=np.percentile(dd,2.5),CI95_hi=np.percentile(dd,97.5),significant=bool(np.percentile(dd,2.5)>0 or np.percentile(dd,97.5)<0)))
for h in HZ:
    paired(h,'A0','B3 ','hist-only: Actual (A0) -> Detrended+trend (B3)'); paired(h,'A0','B4','hist-only: Actual (A0) -> Detrended without trend features (B4)'); paired(h,'B4','B3 ','trend features: B4 -> B3 (adds trend features)')
    paired(h,'A1 Actual: hist + planned price|predicted','B1 Detrended: hist + trend + planned P|predicted','planned price, PREDICTED price: Actual (A1) -> Detrended (B1)'); paired(h,'B2 Detrended: hist + planned P (no trend features)|predicted','B1 Detrended: hist + trend + planned P|predicted','trend features with planned P: B2 -> B1')
    paired(h,'A1 Actual: hist + planned price|oracle','B1 Detrended: hist + trend + planned P|oracle','planned price, ORACLE price: Actual (A1) -> Detrended (B1)')
PT=pd.DataFrame(pt); PT.to_csv(O+'demand_representation_paired_tests.csv',index=False); print(PT.round(3).to_string(index=False))
print('done')
