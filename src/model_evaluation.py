"""Part 17: model evaluation (chronological only). Breakdowns, interval coverage, rolling-origin validation, ablation analysis, plots."""
import numpy as np, pandas as pd, json, time, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from modeling_core import *
from config import O; H=[1,7,14,30]; log=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True); rng=np.random.default_rng(1)
def best_cols(T,prefix,target):
    v=T[T.split=='validation']; sc={c:np.abs(v[c]-v[target]).sum() for c in T.columns if c.startswith(prefix)}; return min(sc,key=sc.get)
def breakdowns():
    dem=[];pri=[];cov=[]
    for h in H:
        T=pd.read_pickle(O+f'demand_predictions_h{h}.pkl'); T=T[T.y_sold>=0]; bm=best_cols(T,'pred_','y_sold'); bb=best_cols(T,'bl_','y_sold'); te=T[T.split=='test'].copy(); te['month']=pd.to_datetime(te.date).dt.to_period('M').astype(str)
        for gname in ['store','item','month']:
            for gk,g in te.groupby(gname):
                for nm,col in [('best ML: '+bm[5:],bm),('best baseline: '+bb[3:],bb)]: dem.append(dict(horizon=h,level=gname,group=gk,model=nm,**metrics(g.y_sold,g[col])))
        for c in [c for c in te.columns if c.startswith('pred_')]:
            lo,hi=te['lo_'+c[5:]],te['hi_'+c[5:]]; cov.append(dict(target='demand',horizon=h,model=c[5:],coverage_90=((te.y_sold>=lo)&(te.y_sold<=hi)).mean(),mean_width=(hi-lo).mean()))
        T=pd.read_pickle(O+f'price_predictions_h{h}.pkl'); bm=best_cols(T,'pred_','y_mrp'); bb=best_cols(T,'bl_','y_mrp'); te=T[T.split=='test'].copy(); te['month']=pd.to_datetime(te.date).dt.to_period('M').astype(str)
        for gname in ['store','item','month']:
            for gk,g in te.groupby(gname):
                for nm,col in [('best ML: '+bm[5:],bm),('best baseline: '+bb[3:],bb)]: pri.append(dict(horizon=h,level=gname,group=gk,model=nm,**metrics(g.y_mrp,g[col],mape=True)))
        for c in [c for c in te.columns if c.startswith('pred_')]:
            lo,hi=te['lo_'+c[5:]],te['hi_'+c[5:]]; cov.append(dict(target='price',horizon=h,model=c[5:],coverage_90=((te.y_mrp>=lo)&(te.y_mrp<=hi)).mean(),mean_width=(hi-lo).mean()))
    pd.DataFrame(dem).to_csv(O+'eval_demand_breakdown.csv',index=False); pd.DataFrame(pri).to_csv(O+'eval_price_breakdown.csv',index=False); C=pd.DataFrame(cov); C.to_csv(O+'eval_interval_coverage.csv',index=False); print(C.round(3).to_string(index=False))
def plots():
    fig,axs=plt.subplots(2,2,figsize=(15,8))
    for ax,h in zip(axs.ravel(),H):
        T=pd.read_pickle(O+f'demand_predictions_h{h}.pkl'); T=T[(T.y_sold>=0)]; bm=best_cols(T,'pred_','y_sold'); te=T[T.split=='test']; g=te.groupby('date').agg(a=('y_sold','sum'),p=(bm,'sum'),lo=('lo_'+bm[5:],'sum'),hi=('hi_'+bm[5:],'sum'))
        g=g.rolling(3,center=True,min_periods=1).mean(); ax.plot(g.index,g.a,label='Actual',color='k'); ax.plot(g.index,g.p,label=f'Predicted ({bm[5:]})',color='tab:red'); ax.set_title(f'Demand h={h}: total Sold Qty/day, test May-Aug 2026 (3-day smoothed)'); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(O+'figs/demand_actual_vs_predicted.png',dpi=130); plt.close()
    fig,axs=plt.subplots(1,4,figsize=(18,4.2))
    for ax,h in zip(axs,H):
        T=pd.read_pickle(O+f'demand_predictions_h{h}.pkl'); te=T[(T.split=='test')&(T.y_sold>=0)]; cols=[c for c in te.columns if c.startswith('pred_') or c.startswith('bl_')]
        ax.boxplot([ (te[c]-te.y_sold).clip(-10,10) for c in cols],showfliers=False); ax.set_xticklabels([c.replace('pred_','').replace('bl_','')[:14] for c in cols],rotation=60,fontsize=7); ax.axhline(0,color='r',lw=.5); ax.set_title(f'Forecast error (pred-actual), h={h}')
    plt.tight_layout(); plt.savefig(O+'figs/demand_error_boxplots.png',dpi=130); plt.close()
    fig,axs=plt.subplots(1,2,figsize=(13,4.2))
    for ax,h in zip(axs,[1,30]):
        T=pd.read_pickle(O+f'price_predictions_h{h}.pkl'); te=T[T.split=='test']; bm=best_cols(T,'pred_','y_mrp'); g=te.groupby('date').agg(a=('y_mrp','mean'),p=(bm,'mean'),n=('mrp_last','mean'))
        ax.plot(g.index,g.a,'k',label='Actual mean MRP'); ax.plot(g.index,g.p,'tab:red',label=f'Model ({bm[5:]})'); ax.plot(g.index,g.n,'tab:blue',ls=':',label='Naive (last MRP)'); ax.set_title(f'MRP h={h} (mean over rows, test)'); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(O+'figs/price_actual_vs_predicted.png',dpi=130); plt.close()
def rolling_origin():
    """Rolling-origin (expanding window) validation: refit at each origin on data BEFORE it, evaluate the next 2 months."""
    best_d=json.load(open(O+'best_params_demand.json')); best_p=json.load(open(O+'best_params_price.json')); B=Base(); item_mean=B.df[B.df.Date<=SPLIT['train_end']].groupby('Item Name').MRP.mean(); out=[]
    origins=['2026-01-01','2026-03-01','2026-05-01','2026-07-01']
    for h in [1,7]:
        X=B.build(h,'nonlinear'); d=pd.to_datetime(X.date); ok=(X.y_sold>=0).values; f=demand_features(X,'nonlinear'); fp=price_features(X,'nonlinear'); y=X.y_sold.values
        base=X.mrp_last.fillna(X.item.map(item_mean)).fillna(item_mean.mean()).values; r=np.log(X.y_mrp.values/base); bl=baselines(B,X,h,None)
        for o in origins:
            o=pd.Timestamp(o); tr=(d<o-pd.Timedelta(days=h)).values; te=((d>=o)&(d<o+pd.DateOffset(months=2))).values
            m=make_hgb('poisson',**best_d['hgb']).fit(X.loc[tr&ok,f],y[tr&ok]); p=np.maximum(m.predict(X.loc[te&ok,f]),0)
            out.append(dict(target='demand',horizon=h,origin=str(o.date()),model='HistGB-Poisson',**metrics(y[te&ok],p)))
            for nm in ['Seasonal naive (same weekday)','Moving average 7d']: out.append(dict(target='demand',horizon=h,origin=str(o.date()),model=nm,**metrics(y[te&ok],np.asarray(bl[nm])[te&ok])))
            mp=make_hgb('squared_error',**best_p['hgb']).fit(X.loc[tr,fp],r[tr]); pp=base[te]*np.exp(mp.predict(X.loc[te,fp])); out.append(dict(target='price',horizon=h,origin=str(o.date()),model='HistGB',**metrics(X.y_mrp.values[te],pp,mape=True)))
            out.append(dict(target='price',horizon=h,origin=str(o.date()),model='Naive (last MRP)',**metrics(X.y_mrp.values[te],base[te],mape=True))); log('rolling',h,o.date())
    R=pd.DataFrame(out); R.to_csv(O+'rolling_origin_validation.csv',index=False); print(R[['target','horizon','origin','model','MAE','WAPE','Bias_pct']].round(3).to_string(index=False))
def ablation_analysis(nboot=400):
    A=pd.read_csv(O+'ablation_results.csv'); cats=sorted(pd.read_pickle(O+'clean.pkl').category.unique()); out=[]; rowsby=[]
    for h in H:
        T=pd.read_pickle(O+f'ablation_predictions_h{h}.pkl'); T['week']=pd.to_datetime(T.date).dt.isocalendar().week.astype(int)+100*pd.to_datetime(T.date).dt.year; T['category']=[cats[i] for i in T.cat_code]
        wk=np.sort(T.week.unique()); wi={w:i for i,w in enumerate(wk)}; Wm=T.week.map(wi).values
        def agg(vals):
            M=np.zeros(len(wk)); np.add.at(M,Wm,vals); return M
        yabs=agg(np.abs(T.y_sold.values)); eA=agg(np.abs(T['origin|A']-T.y_sold).values)
        cols=[c for c in T.columns if '|' in c and c!='origin|A']
        for c in cols:
            eX=agg(np.abs(T[c]-T.y_sold).values); cnt=np.array([np.bincount(rng.integers(0,len(wk),len(wk)),minlength=len(wk)) for _ in range(nboot)])
            d=(cnt@eA-cnt@eX)/(cnt@yabs)*100; pt=(eA.sum()-eX.sum())/yabs.sum()*100
            maeA=np.abs(T['origin|A']-T.y_sold).mean(); maeX=np.abs(T[c]-T.y_sold).mean()
            out.append(dict(horizon=h,convention=c.split('|')[0],model=c.split('|')[1],WAPE_pts_improvement=pt,CI95_lo=np.percentile(d,2.5),CI95_hi=np.percentile(d,97.5),MAE_improvement_pct=(maeA-maeX)/maeA*100,significant_at_95=bool(np.percentile(d,2.5)>0 or np.percentile(d,97.5)<0)))
            if c in ('origin|D','target|D'):
                for gname in ['store','category','item']:
                    for gk,g in T.groupby(gname):
                        a=np.abs(g['origin|A']-g.y_sold).sum(); x=np.abs(g[c]-g.y_sold).sum(); rowsby.append(dict(horizon=h,convention=c.split('|')[0],level=gname,group=gk,n=len(g),WAPE_A=a/np.abs(g.y_sold).sum()*100,WAPE_D=x/np.abs(g.y_sold).sum()*100,improvement_pts=(a-x)/np.abs(g.y_sold).sum()*100))
    R=pd.DataFrame(out); R.to_csv(O+'ablation_improvement.csv',index=False); G=pd.DataFrame(rowsby); G.to_csv(O+'ablation_breakdown.csv',index=False)
    print(R.round(3).to_string(index=False)); print(G[(G.level!='item')&(G.horizon==1)].round(3).to_string(index=False))
    fig,ax=plt.subplots(figsize=(10,4.5)); T=A[A.split=='test']; piv=T.pivot_table(index=['horizon'],columns=['convention','model'],values='WAPE')
    piv.plot(kind='bar',ax=ax,width=.85); ax.set_ylabel('WAPE % (test)'); ax.set_title('Weather ablation: test WAPE by horizon'); ax.legend(fontsize=6,ncol=2); plt.tight_layout(); plt.savefig(O+'figs/ablation_wape.png',dpi=130)
if __name__=='__main__':
    import sys
    if 'breakdown' in sys.argv: breakdowns(); plots()
    if 'rolling' in sys.argv: rolling_origin()
    if 'ablation' in sys.argv: ablation_analysis()
