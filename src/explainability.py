"""Part 18: explainability (SHAP is NOT installed here -> permutation importance + partial dependence are used instead; see README). Associations only, not causal."""
import numpy as np, pandas as pd, joblib, matplotlib, time; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from modeling_core import *
from config import O; log=lambda *a: print(time.strftime('%H:%M:%S'),*a,flush=True); rng=np.random.default_rng(3)
def groups(f):
    g={'Sold history (lags/rolling)':[c for c in f if c.startswith('sold_') or c in('obs_rate28','days_since_record','series_age')],'Supply history':[c for c in f if c.startswith('supply_')],
       'MRP history':[c for c in f if c.startswith('mrp_')],'Weather: current':[c for c in f if c.startswith('w_') and not any(k in c for k in ['_lag','_ma','_cum','_std7','_sq','_x_','_flag'])],
       'Weather: lags/rolling/cumulative':[c for c in f if c.startswith('w_') and any(k in c for k in ['_lag','_ma','_cum','_std7']) and '_flag' not in c],
       'Weather: nonlinear/thresholds':[c for c in f if c.startswith('w_') and any(k in c for k in ['_sq','_x_','_flag'])],'Calendar':[c for c in f if c in CAL],'Store/item/category identity':[c for c in f if c in IDS]}
    return {k:v for k,v in g.items() if v}
def perm_group(model,X,y,f,metric,groups_,rep=3,transform=lambda p:p):
    base=metric(y,transform(model.predict(X[f]))); out=[]
    for gname,cols in groups_.items():
        d=[]
        for _ in range(rep):
            Z=X[f].copy(); ix=rng.permutation(len(Z)); Z[cols]=Z[cols].values[ix]; d.append(metric(y,transform(model.predict(Z)))-base)
        out.append(dict(group=gname,n_features=len(cols),importance=np.mean(d),sd=np.std(d)))
    return pd.DataFrame(out).sort_values('importance',ascending=False),base
def perm_feat(model,X,y,f,metric,rep=2,transform=lambda p:p):
    base=metric(y,transform(model.predict(X[f]))); out=[]
    for c in f:
        d=[]
        for _ in range(rep):
            Z=X[f].copy(); Z[c]=Z[c].values[rng.permutation(len(Z))]; d.append(metric(y,transform(model.predict(Z)))-base)
        out.append(dict(feature=c,importance=np.mean(d)))
    return pd.DataFrame(out).sort_values('importance',ascending=False)
def pdp(model,X,f,feat,n=3000,grid=20,transform=lambda p:p):
    S=X[f].sample(min(n,len(X)),random_state=0).copy(); lo,hi=np.nanpercentile(X[feat],[2,98]); gr=np.linspace(lo,hi,grid); m=[]
    for v in gr: S[feat]=v; m.append(transform(model.predict(S)).mean())
    return gr,np.array(m)
def main():
    B=Base(); res={}
    for h in [1,7]:
        X=B.build(h,'nonlinear'); tr,va,te=split_masks(X); ok=(X.y_sold>=0).values; m=te&ok; art=joblib.load(O+f'models/demand_HistGB_Poisson_h{h}.joblib'); mod,f=art['model'],art['features']
        Xt=X.loc[m].sample(9000,random_state=0); y=Xt.y_sold.values; mae=lambda a,b:np.abs(a-b).mean(); tf=lambda p:np.maximum(p,0)
        G,base=perm_group(mod,Xt,y,f,mae,groups(f),rep=3,transform=tf); G['horizon']=h; G['base_MAE']=base; res[f'group_{h}']=G; log('group',h,'\n',G.round(4).to_string(index=False))
        Fm=perm_feat(mod,Xt,y,f,mae,rep=2,transform=tf); Fm['horizon']=h; Fm.to_csv(O+f'explain_demand_feature_importance_h{h}.csv',index=False); log(Fm.head(15).round(4).to_string(index=False))
        fig,axs=plt.subplots(2,4,figsize=(17,7))
        for ax,ft in zip(axs.ravel(),['w_temp_avg','w_humidity','w_precip','w_precip_cum7','w_temp_avg_ma7','sold_ma7','mrp_last','dow']):
            gr,pv=pdp(mod,X.loc[m],f,ft,transform=tf); ax.plot(gr,pv); ax.set_title(ft); ax.set_ylabel('mean predicted Sold Qty')
        plt.suptitle(f'Partial dependence, demand HistGB h={h} (association, not causal)'); plt.tight_layout(); plt.savefig(O+f'figs/pdp_demand_h{h}.png',dpi=120); plt.close()
        # item-level group importance for 6 highest-volume items
        top=Xt.item.value_counts().index[:6]; rows=[]
        for it in top:
            Xi=X.loc[m&(X.item==it).values]; 
            if len(Xi)<200: continue
            Gi,bi=perm_group(mod,Xi,Xi.y_sold.values,f,mae,groups(f),rep=2,transform=tf); Gi['item']=it; Gi['horizon']=h; rows.append(Gi)
        pd.concat(rows).to_csv(O+f'explain_item_group_importance_h{h}.csv',index=False)
        # price model group importance
        if h==7:
            pa=joblib.load(O+f'models/price_HistGB_h{h}.joblib'); pm,pf=pa['model'],pa['features']; im=pd.read_pickle(O+'clean.pkl').groupby('Item Name').MRP.mean()
            base_=X.mrp_last.fillna(X.item.map(im)).values; r=np.log(X.y_mrp.values/base_); Xp=X.loc[te].sample(9000,random_state=0); rp=r[X.index.get_indexer(Xp.index)]
            Gp,bp=perm_group(pm,Xp,rp,pf,lambda a,b:np.abs(a-b).mean(),groups(pf),rep=3); Gp['horizon']=h; res['price']=Gp; Gp.to_csv(O+'explain_price_group_importance_h7.csv',index=False); log('price\n',Gp.round(5).to_string(index=False))
    pd.concat([res['group_1'],res['group_7']]).to_csv(O+'explain_demand_group_importance.csv',index=False)
if __name__=='__main__': main()
