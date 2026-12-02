"""Streamlit dashboard. Run:  streamlit run src/dashboard.py     (python -m streamlit run dashboard.py)
Reads pre-computed tables/models from outputs/ -- NOTHING is retrained on start-up.
GLOBAL SWITCH (sidebar): Actual Price | Positive Adjusted Detrended Price | Compare both side by side.
Positive adjusted detrended price is an ANALYTICAL representation, never the market price: revenue and business-facing prices always use reconstructed ACTUAL rupees."""
import os, io, sys, numpy as np, pandas as pd
import streamlit as st, plotly.express as px, plotly.graph_objects as go
sys.path.insert(0, os.path.dirname(__file__))
from config import O
st.set_page_config(page_title='Weather-aware retail forecasting', layout='wide')
ACT='Actual Price'; DET='Positive Adjusted Detrended Price'; BOTH='Compare both side by side'
@st.cache_data
def load():
    df=pd.read_pickle(O+'clean.pkl'); inv=pd.read_pickle(O+'inventory.pkl'); W=pd.read_pickle(O+'weather_daily.pkl'); return df,inv,W
@st.cache_data
def load_rep():
    p=O+'price_representation_dataset.csv'; return pd.read_csv(p,parse_dates=['Date']) if os.path.exists(p) else pd.DataFrame()
@st.cache_resource
def forecaster():
    from forecasting import Forecaster; return Forecaster()
def csv(name):
    p=O+name; return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()
def img(name,caption=None):
    p=O+'figs/'+name
    if os.path.exists(p): st.image(p,caption=caption,use_container_width=True)
    else: st.info(f'{name} not generated')
def rep_filter(df,col,mode):
    """keep rows of the selected representation(s) in a table that has a representation/label column"""
    if df.empty or col not in df.columns or mode=='both': return df
    key='Actual' if mode=='actual' else 'detrended'
    return df[df[col].astype(str).str.contains(key,case=False)]
df,inv,W=load(); RP=load_rep(); last=df.Date.max()
st.title('Weather-aware retail price, demand & inventory forecasting')
st.caption(f'Data: {df.Date.min().date()} to {last.date()} | {df.Store.nunique()} stores | {df["Item Name"].nunique()} items. Forecasts are statistical predictions; weather/price effects are associations, not causal. MRP = list price, not verified transaction price; Sold Qty = observed sales, not unconstrained demand.')
# ---------------- sidebar ----------------
sb=st.sidebar; sb.header('Select Price Representation')
price_rep=sb.radio('Select Price Representation',[ACT,DET,BOTH],index=0,help='Controls ALL price analysis, price forecasting, price-demand analysis, scenarios, tables and downloads. Detrended = (MRP - causal trend forecast) + a training-only constant so it is strictly positive. It is NOT the market price; reconstructed actual MRP is always shown.')
pmode={ACT:'actual',DET:'detrended',BOTH:'both'}[price_rep]
if pmode!='actual': sb.warning('Positive adjusted detrended price is an analytical transformation, not the actual MRP. Revenue is always computed from the reconstructed ACTUAL price.')
sb.header('Selection')
store=sb.selectbox('Store',sorted(df.Store.unique()))
items=sorted(df[df.Store==store]['Item Name'].unique()); item=sb.selectbox('Item',items)
dr=sb.date_input('Historical date range',value=(df.Date.min().date(),last.date()),min_value=df.Date.min().date(),max_value=last.date())
d0,d1=(pd.Timestamp(dr[0]),pd.Timestamp(dr[1])) if isinstance(dr,(tuple,list)) and len(dr)==2 else (df.Date.min(),last)
fstart=sb.date_input('Forecast start date',value=(last+pd.Timedelta(days=1)).date(),min_value=(df.Date.min()+pd.Timedelta(days=60)).date(),max_value=(last+pd.Timedelta(days=1)).date(),help='Data end on '+str(last.date())+'. A start date inside the data = a back-test you can compare with actuals.')
horizon=sb.radio('Forecast horizon (days)',[1,7,14,30],index=1)
from forecasting import WEATHER_SCENARIOS
wscen=sb.selectbox('Weather scenario',WEATHER_SCENARIOS,help='Strict = no future weather is used (default). Other options are hypothetical and available in Actual-price mode only.')
from scenario_analysis import LEVELS
pscen=sb.selectbox('Price scenario',list(LEVELS),help='Hypothetical multiplier. Actual mode: on the predicted MRP. Detrended mode: on the positive adjusted detrended price P (trend kept separate), then reconstructed to actual price. Association-based, not causal.')
sdf=df[(df.Store==store)&(df['Item Name']==item)&(df.Date>=d0)&(df.Date<=d1)].sort_values('Date')
sinv=inv[(inv.Store==store)&(inv['Item Name']==item)&(inv.Date>=d0)&(inv.Date<=d1)].sort_values('Date')
srp=RP[(RP.Store==store)&(RP.Item==item)&(RP.Date>=d0)&(RP.Date<=d1)].sort_values('Date') if not RP.empty else pd.DataFrame()
origin=pd.Timestamp(fstart)-pd.Timedelta(days=1)
@st.cache_data(show_spinner='Forecasting...')
def run_forecast(store,item,origin,horizon,mult,wscen,pmode):
    return forecaster().forecast(store,item,origin,horizon,price_mult=mult,weather=wscen,price_mode=pmode)
try: F=run_forecast(store,item,origin,horizon,LEVELS[pscen],wscen,pmode); ferr=None
except Exception as e: F=pd.DataFrame(); ferr=str(e)
Fa=F[F.Price_Mode==ACT] if (not F.empty and 'Price_Mode' in F) else pd.DataFrame(); Fd=F[F.Price_Mode==DET] if (not F.empty and 'Price_Mode' in F) else pd.DataFrame()
MODES=[(ACT,Fa)] if pmode=='actual' else [(DET,Fd)] if pmode=='detrended' else [(ACT,Fa),(DET,Fd)]
Fsel=Fd if pmode=='detrended' else Fa
if pmode=='actual': st.info('Price representation: ACTUAL PRICE (MRP in rupees).')
elif pmode=='detrended': st.warning('Price representation: POSITIVE ADJUSTED DETRENDED PRICE (analytical units, not rupees of market price). Reconstructed actual MRP is shown wherever prices or revenue matter.')
else: st.info('Comparing BOTH price representations side by side.')
tabs=st.tabs(['A Overview','B History','C Inventory','D Weather impact','E Price-demand','F Price forecast','G Demand forecast','H Weather ablation','I Explainability','J Inventory recs','K Integrated forecast','L Price representation comparison'])
# A
with tabs[0]:
    st.subheader('Market overview (all stores, selected date range)'); a=df[(df.Date>=d0)&(df.Date<=d1)]
    c=st.columns(4); c[0].metric('Total Sold Qty',f'{a["Sold Qty"].sum():,.0f}'); c[1].metric('Total Supply Qty',f'{a["Supply Qty"].sum():,.0f}'); c[2].metric('Average MRP (actual, Rs)',f'{a.MRP.mean():.1f}'); c[3].metric('Avg daily Sold per record',f'{a["Sold Qty"].mean():.2f}')
    s=a.groupby('Store').agg(sold=('Sold Qty','sum'),supply=('Supply Qty','sum'),avg_mrp=('MRP','mean')); s['sell_through_%']=np.where(s.supply>0,100*s.sold/s.supply,np.nan)
    st.plotly_chart(px.bar(s.reset_index(),x='Store',y=['sold','supply'],barmode='group',title='Store performance'),use_container_width=True); st.dataframe(s.round(2))
    p=a.groupby('Item Name').agg(sold=('Sold Qty','sum'),supply=('Supply Qty','sum'),avg_mrp=('MRP','mean')).sort_values('sold',ascending=False); p['sell_through_%']=np.where(p.supply>0,100*p.sold/p.supply,np.nan)
    st.plotly_chart(px.bar(p.head(20).reset_index(),x='Item Name',y='sold',title='Top 20 items by Sold Qty'),use_container_width=True); st.dataframe(p.round(2))
# B
with tabs[1]:
    st.subheader(f'{store} | {item}')
    if sdf.empty: st.warning('No records in range')
    else:
        st.plotly_chart(px.line(sdf,x='Date',y='Sold Qty',title='Daily Sold Qty (missing days are gaps, not zeros)'),use_container_width=True)
        st.plotly_chart(px.line(sdf,x='Date',y='Supply Qty',title='Daily Supply Qty'),use_container_width=True)
        if pmode in('actual','both'): st.plotly_chart(px.line(sdf,x='Date',y='MRP',title='Historical ACTUAL MRP (Rs)'),use_container_width=True)
        if pmode in('detrended','both'):
            if srp.empty: st.info('price_representation_dataset.csv not found')
            else:
                st.markdown('**Price detrending panel (causal trend: only prices up to each date are used)**'); c0=float(srp['Adjustment Constant'].iloc[0]); st.metric('Adjustment constant for this series (training-only, frozen)',f'{c0:.3f}')
                fig=go.Figure(); fig.add_scatter(x=srp.Date,y=srp['Actual MRP'],name='Original Actual MRP (Rs)'); fig.add_scatter(x=srp.Date,y=srp['Estimated Trend (causal, info<=date)'],name='Estimated Trend (Rs)'); fig.update_layout(title='ACTUAL price and estimated trend (Rs)'); st.plotly_chart(fig,use_container_width=True)
                fig=go.Figure(); fig.add_scatter(x=srp.Date,y=srp['Raw Detrended Price'],name='Raw Detrended Price (MRP - trend)'); fig.add_scatter(x=srp.Date,y=srp['Positive Adjusted Detrended Price'],name='Positive Adjusted Detrended Price (= raw + constant)'); fig.update_layout(title='DETRENDED representation (analytical units, NOT market price)'); st.plotly_chart(fig,use_container_width=True)
                st.dataframe(srp[['Date','Actual MRP','Estimated Trend (causal, info<=date)','Raw Detrended Price','Adjustment Constant','Positive Adjusted Detrended Price','Split','P_positive']].tail(60).round(3))
        wk=sdf.set_index('Date')[['Sold Qty','Supply Qty']].resample('W').sum(); mo=sdf.set_index('Date')[['Sold Qty','Supply Qty']].resample('MS').sum()
        c=st.columns(2); c[0].plotly_chart(px.line(wk.reset_index(),x='Date',y=['Sold Qty','Supply Qty'],title='Weekly totals'),use_container_width=True); c[1].plotly_chart(px.line(mo.reset_index(),x='Date',y=['Sold Qty','Supply Qty'],title='Monthly totals'),use_container_width=True)
        b=sdf.assign(weekday=sdf.Date.dt.day_name(),month=sdf.Date.dt.strftime('%Y-%m')); c=st.columns(2); c[0].plotly_chart(px.box(b,x='weekday',y='Sold Qty',title='Sold Qty by weekday'),use_container_width=True); c[1].plotly_chart(px.box(b,x='month',y='Sold Qty',title='Sold Qty by month'),use_container_width=True)
# C
with tabs[2]:
    st.subheader('Inventory tracking (separate from demand modelling)'); st.warning('Opening stock before 2024-01-01 is NOT in the data. Absolute stock/availability is therefore UNKNOWN; only cumulative KNOWN movement (Supply - Net Sold) is shown, restarting after every missing-date gap. Negative Sold Qty is preserved as recorded.')
    cols=['Date','Supply Qty','Opening Stock Display','Sold Qty','Net Sold Qty','Initial Stock Status','Negative Sales Flag','Inventory Reconciliation Status','Net Movement','Cum Known Movement (segment)','Inferred Min Opening Stock For Segment (ESTIMATE)']
    t=sinv[cols].rename(columns={'Opening Stock Display':'Opening Stock'}); t['Availability']='UNKNOWN'; t['Closing Availability']='UNKNOWN'; st.dataframe(t,height=350)
    if not sinv.empty: st.plotly_chart(px.line(sinv,x='Date',y='Cum Known Movement (segment)',color='Segment',title='Cumulative known movement within gap-free segments (relative, not absolute stock)'),use_container_width=True)
    st.markdown('**Negative Sold Qty investigation (all 39 records)**'); neg=csv('negative_sales_investigation.csv'); only=st.checkbox('Only selected store/item',False); st.dataframe(neg[(neg.Store==store)&(neg.Item==item)] if only else neg)
    st.dataframe(csv('inventory_series_summary.csv').query('Store==@store and `Item Name`==@item'))
# D
with tabs[3]:
    st.subheader('Weather impact (statistical analysis precedes ML)'); st.info('Key caveat: weather is one series for all rows (not independent). Raw correlations are largely SEASONAL; they vanish when month-of-year is controlled.')
    st.markdown(f'**Weather vs PRICE under the selected representation ({price_rep})**'); wp=csv('weather_price_actual_vs_detrended.csv')
    if not wp.empty:
        st.dataframe(rep_filter(wp,'representation',pmode).round(4)); st.dataframe(rep_filter(csv('weather_price_identification_summary.csv'),'representation',pmode).round(3))
    cor=csv('weather_correlations.csv')
    if not cor.empty:
        tgt=st.selectbox('Target index (demand / supply; price rows below are Actual-price based)',cor.target.unique()); st.dataframe(cor[cor.target==tgt].round(4)); img('weather_correlation_heatmap.png')
    st.markdown('**Hierarchical regression (series FE, week-clustered SE)**'); st.dataframe(csv('hierarchical_model_comparison.csv').round(4)); st.dataframe(csv('hierarchical_weather_coefficients.csv').round(4))
    st.markdown('**Nonlinear effects and thresholds**'); img('nonlinear_weather_curves.png'); st.dataframe(csv('nonlinear_weather_overall.csv').round(4)); st.dataframe(csv('rainfall_category_effects.csv').round(4))
    st.markdown('**Precipitation analysis (rainfall, cumulative rain, rain bands, lags, heterogeneity)**'); img('precipitation_analysis.png')
    pc=csv('precip_correlations.csv')
    if not pc.empty:
        pt_=st.selectbox('Precipitation target',pc.target.unique(),key='pt'); st.dataframe(pc[pc.target==pt_].round(4))
    st.dataframe(csv('precip_band_effects.csv').round(4)); st.dataframe(csv('precip_regressions.csv').round(4)); st.dataframe(csv('precip_heterogeneity.csv').round(4))
    st.markdown('**Store / item heterogeneity**'); c=st.columns(2); c[0].dataframe(csv('weather_effects_by_store.csv').round(4)); c[1].dataframe(csv('weather_effects_by_item.csv').round(4)); img('item_temperature_effects.png'); st.dataframe(csv('temperature_thresholds_by_store_item.csv').round(4))
    st.markdown('**Lagged weather for the selected series** (Spearman of Sold Qty with weather at lag L; descriptive, unadjusted)')
    if not sdf.empty:
        rows=[]
        for v in ['temp_avg','humidity','precip','cloud','sun_hours','wind']:
            for L in [0,1,2,3,7,14]:
                x=W[v].shift(L).reindex(sdf.Date).values; m=~np.isnan(x)
                if m.sum()>30: rows.append(dict(variable=v,lag=L,spearman=pd.Series(x[m]).corr(pd.Series(sdf['Sold Qty'].values[m]),method='spearman')))
        st.plotly_chart(px.line(pd.DataFrame(rows),x='lag',y='spearman',color='variable',markers=True),use_container_width=True)
# E
with tabs[4]:
    st.subheader(f'Price-demand relationship ({price_rep}) - ASSOCIATION, not causal elasticity'); st.warning('MRP is a list price and price changes are not randomised; coefficients below are within-series associations.')
    if not sdf.empty:
        z=sdf[sdf['Sold Qty']>0]
        if pmode in('actual','both'):
            st.plotly_chart(px.scatter(z,x='MRP',y='Sold Qty',log_x=True,log_y=True,title='ACTUAL MRP (Rs) vs Sold Qty (log-log, Sold>0)'),use_container_width=True)
            if len(z)>20 and z.MRP.nunique()>2: b=np.polyfit(np.log(z.MRP),np.log(z['Sold Qty']),1); st.write(f'Simple (unadjusted) slope for this series, actual price: {b[0]:.2f}')
        if pmode in('detrended','both') and not srp.empty:
            zz=srp.merge(z[['Date','Sold Qty']],on='Date'); st.plotly_chart(px.scatter(zz,x='Positive Adjusted Detrended Price',y='Sold Qty',log_y=True,title='POSITIVE ADJUSTED DETRENDED PRICE (analytical units) vs Sold Qty'),use_container_width=True)
    pdr=csv('price_demand_actual_vs_detrended.csv'); st.dataframe(rep_filter(pdr.assign(rep=pdr.spec.str.startswith(('A','C0')).map({True:'Actual',False:'detrended'})) if not pdr.empty else pdr,'rep',pmode).round(4))
    st.dataframe(csv('price_demand_pooled.csv').round(4)); st.dataframe(csv('price_demand_hierarchical.csv').round(4)); c=st.columns(2); c[0].dataframe(csv('price_elasticity_by_store.csv').round(3)); c[1].dataframe(csv('price_elasticity_by_item.csv').round(3)); img('price_elasticity_by_item.png')
    st.dataframe(csv('price_demand_by_store_item_actual_vs_detrended.csv').round(4))
    st.markdown('**Hypothetical price scenarios** (selected store/item, selected horizon, selected representation)')
    if st.button('Run price scenarios'):
        from scenario_analysis import price_scenarios
        for m_,lab in ([('actual',ACT)] if pmode=='actual' else [('detrended',DET)] if pmode=='detrended' else [('actual',ACT),('detrended',DET)]): st.markdown(f'*{lab}*'); st.dataframe(price_scenarios(forecaster(),store,item,origin,horizon,wscen,m_).round(2))
# F
with tabs[5]:
    st.subheader(f'Price forecast ({price_rep})')
    if ferr: st.error(ferr)
    else:
        cc=st.columns(len(MODES))
        for col,(lab,Fm) in zip(cc,MODES):
            with col:
                if Fm.empty: st.info(f'No forecast for {lab}'); continue
                st.markdown(f'**{lab}**'); hist=sdf[sdf.Date>=origin-pd.Timedelta(days=90)]; fig=go.Figure(); fig.add_scatter(x=hist.Date,y=hist.MRP,name='Historical actual MRP (Rs)')
                fig.add_scatter(x=Fm.Date,y=Fm.Predicted_MRP,name='Predicted MRP (Rs)'+('' if lab==ACT else ' [reconstructed from P]')); fig.add_scatter(x=Fm.Date,y=Fm.Upper_Price_Bound,name='Upper 90%',line=dict(dash='dot')); fig.add_scatter(x=Fm.Date,y=Fm.Lower_Price_Bound,name='Lower 90%',line=dict(dash='dot'),fill='tonexty')
                act=df[(df.Store==store)&(df['Item Name']==item)&(df.Date.isin(Fm.Date))]
                if not act.empty: fig.add_scatter(x=act.Date,y=act.MRP,name='Actual (back-test)',mode='markers')
                fig.update_layout(title=f'{lab}: price forecast in ACTUAL rupees'); st.plotly_chart(fig,use_container_width=True)
                if lab==DET:
                    fig2=go.Figure(); fig2.add_scatter(x=Fm.Date,y=Fm.Predicted_P,name='Predicted Positive Adjusted Detrended Price'); fig2.add_scatter(x=Fm.Date,y=Fm.Predicted_Raw_Detrended,name='Predicted Raw Detrended (P - constant)'); fig2.add_scatter(x=Fm.Date,y=Fm.Estimated_Trend_Forecast,name='Forecast trend (Rs)'); fig2.update_layout(title='DETRENDED components (analytical units + trend in Rs)'); st.plotly_chart(fig2,use_container_width=True)
                    st.dataframe(Fm[[c for c in ['Date','Last_observed_MRP','Estimated_Trend_Forecast','Adjustment_Constant','Predicted_Raw_Detrended','Predicted_P','Reconstructed_Predicted_MRP','Lower_Price_Bound','Upper_Price_Bound','Price_Model_Used','Flag'] if c in Fm.columns]].round(3)); 
                    if 'Flag' in Fm and Fm.Flag.fillna('').str.len().gt(0).any(): st.error('Flagged rows (nonpositive P or reconstructed price) - not silently replaced; see Flag column.')
                else: st.dataframe(Fm[['Date','Last_observed_MRP','Predicted_MRP','Lower_Price_Bound','Upper_Price_Bound','Expected_Price_Change_pct','Price_Trend']].round(2))
    pcmp=csv('price_representation_comparison.csv'); st.markdown('**Model comparison (test, chronological, identical evaluable rows, errors in ACTUAL rupees)**')
    if not pcmp.empty: st.dataframe(rep_filter(pcmp[(pcmp.split=='test')&(pcmp.horizon==horizon)],'representation',pmode).round(3))
    st.dataframe(csv('trend_method_selection.csv').round(3)); st.dataframe(csv('price_adjustment_constants.csv').query('Store==@store and Item==@item').round(4)); img('price_actual_vs_predicted.png')
# G
with tabs[6]:
    st.subheader(f'Demand forecast ({price_rep}) - observed-sales forecast; may understate demand if stock-outs occurred')
    if ferr: st.error(ferr)
    else:
        hist=sdf[sdf.Date>=origin-pd.Timedelta(days=90)]; fig=go.Figure(); fig.add_scatter(x=hist.Date,y=hist['Sold Qty'],name='Historical Sold Qty')
        for lab,Fm in MODES:
            if Fm.empty: continue
            fig.add_scatter(x=Fm.Date,y=Fm.Predicted_Demand,name=f'Predicted demand [{lab}]'); fig.add_scatter(x=Fm.Date,y=Fm.Upper_Demand_Bound,name=f'Upper 90% [{lab}]',line=dict(dash='dot')); fig.add_scatter(x=Fm.Date,y=Fm.Lower_Demand_Bound,name=f'Lower 90% [{lab}]',line=dict(dash='dot'))
        act=df[(df.Store==store)&(df['Item Name']==item)&(df.Date.isin(Fsel.Date if not Fsel.empty else []))]
        if not act.empty: fig.add_scatter(x=act.Date,y=act['Sold Qty'],name='Actual (back-test)',mode='markers')
        st.plotly_chart(fig,use_container_width=True)
        if not Fsel.empty: c=st.columns(4); c[0].metric('Total predicted demand',f'{Fsel.Predicted_Demand.sum():.1f}'); c[1].metric('Average daily demand',f'{Fsel.Predicted_Demand.mean():.2f}'); c[2].metric('High-demand date',str(Fsel.loc[Fsel.Predicted_Demand.idxmax(),'Date'].date())); c[3].metric('Low-demand date',str(Fsel.loc[Fsel.Predicted_Demand.idxmin(),'Date'].date()))
    dc=csv('demand_model_comparison.csv'); st.markdown('**Demand model comparison (test; baselines included)**'); st.dataframe(dc[(dc.split=='test')&(dc.horizon==horizon)].round(3))
    dpm=csv('demand_price_mode_comparison.csv'); st.markdown('**Demand by price representation (test; Sold Qty target; identical test rows)**')
    if not dpm.empty: st.dataframe(rep_filter(dpm[dpm.horizon==horizon],'representation',pmode).round(3))
    st.dataframe(csv('eval_interval_coverage.csv').query('target=="demand" and horizon==@horizon').round(3)); img('demand_actual_vs_predicted.png'); img('demand_error_boxplots.png'); st.dataframe(csv('rolling_origin_validation.csv').round(3))
# H
with tabs[7]:
    st.subheader('Weather ablation: A none, B current, C +lags/rolling, D +nonlinear'); st.dataframe(csv('ablation_results.csv').round(3)); st.dataframe(csv('ablation_improvement.csv').round(3)); st.dataframe(csv('ablation_breakdown.csv').round(3)); st.dataframe(csv('ablation_seed_stability.csv').round(3)); st.dataframe(csv('feature_selection_comparison.csv').round(3)); img('ablation_wape.png')
    st.markdown('**Weather contribution under each price representation (demand)**'); st.dataframe(rep_filter(csv('weather_contribution_actual_vs_detrended.csv'),'comparison',pmode).round(3))
# I
with tabs[8]:
    st.subheader(f'Explainability ({price_rep}; permutation importance & partial dependence; SHAP not used for the reported results)'); st.dataframe(csv('explain_demand_group_importance.csv').round(4))
    if pmode in('actual','both'): st.markdown('**Price model feature groups - ACTUAL price**'); st.dataframe(csv('explain_price_group_importance_h7.csv').round(5))
    if pmode in('detrended','both'): st.markdown('**Price model feature groups - DETRENDED (P)**'); st.dataframe(csv('explain_price_dt_group_importance_h7.csv').round(5)); st.markdown('**Demand model B1 feature groups (incl. trend features)**'); st.dataframe(csv('explain_demand_dt_group_importance_h7.csv').round(5))
    img('pdp_demand_h1.png'); img('pdp_demand_h7.png'); fi=csv('explain_demand_feature_importance_h7.csv'); st.dataframe(fi.head(25)); st.dataframe(csv('explain_item_group_importance_h7.csv'))
# J
with tabs[9]:
    st.subheader('Inventory recommendations'); lt=st.slider('Lead time (days)',1,14,2); sl=st.slider('Service level',0.80,0.99,0.90); use=st.checkbox('I have a VERIFIED on-hand quantity'); oh=st.number_input('Verified on-hand quantity',min_value=0.0,value=0.0) if use else None
    if not Fsel.empty:
        from inventory_recommendations import recommend; rec,D=recommend(Fsel,lt,sl,oh); st.caption(f'Demand source: {DET if pmode=="detrended" else ACT} forecast. Inventory logic uses quantities only.'); st.json(rec); st.dataframe(D.round(2)); st.plotly_chart(px.line(D,x='Date',y=[c for c in D.columns if c!='Date'],title='Forecast demand / projected balance'),use_container_width=True)
# K
with tabs[10]:
    st.subheader(f'Integrated forecast ({price_rep}): price -> demand -> gross revenue (not profit; computed in reconstructed ACTUAL rupees)')
    if ferr: st.error(ferr)
    elif not F.empty:
        T=F.rename(columns={'Predicted_MRP':'Predicted MRP (Rs, actual units)','Predicted_Demand':'Predicted Demand','Expected_Revenue':'Expected Revenue (Rs)','Weather_Scenario':'Weather Scenario','Lower_Price_Bound':'Lower Price Bound','Upper_Price_Bound':'Upper Price Bound','Lower_Demand_Bound':'Lower Demand Bound','Upper_Demand_Bound':'Upper Demand Bound'})
        base_cols=['Date','Store','Item','Price_Mode','Predicted MRP (Rs, actual units)','Predicted Demand','Expected Revenue (Rs)','Weather Scenario','Lower Price Bound','Upper Price Bound','Lower Demand Bound','Upper Demand Bound','Price_Scenario','Expected_Price_Change_pct','Expected_Demand_Change_pct']
        extra=['Last_observed_MRP','Estimated_Trend_Forecast','Adjustment_Constant','Predicted_Raw_Detrended','Predicted_P','Scenario_P','Reconstructed_Predicted_MRP','Scenario_MRP','Price_Model_Used','Flag']; T=T[[c for c in base_cols+extra if c in T.columns]]; st.dataframe(T.round(2))
        st.download_button('Download CSV',T.to_csv(index=False).encode(),f'forecast_{store}_{item}_{pmode}.csv','text/csv'); b=io.BytesIO(); T.to_excel(b,index=False); st.download_button('Download Excel',b.getvalue(),f'forecast_{store}_{item}_{pmode}.xlsx')
        for mm,lab in [('actual','ACTUAL price'),('detrended','DETRENDED price')]:
            ex=csv(f'forecast_export_all_active_series_30d_{mm}.csv') if os.path.exists(O+f'forecast_export_all_active_series_30d_{mm}.csv') else (csv('forecast_export_all_active_series_30d.csv') if mm=='actual' else pd.DataFrame())
            if not ex.empty and (pmode in(mm,'both')): st.download_button(f'Download pre-computed 30-day forecast, ALL active series ({lab}) CSV',ex.to_csv(index=False).encode(),f'forecast_all_active_series_30d_{mm}.csv','text/csv',key='dl'+mm)
        st.caption('Intervals: split-conformal 90% from validation residuals; price uncertainty is NOT propagated into the demand interval. Revenue = (reconstructed) predicted MRP x predicted Sold Qty. Detrended P is never used directly for revenue.')
# L
with tabs[11]:
    st.subheader('Price representation comparison: Actual Price vs Positive Adjusted Detrended Price (identical chronological test period)')
    tb=csv('price_representation_report_table.csv')
    if tb.empty: st.info('Run price_representation_report.py to create the comparison table.')
    else:
        st.dataframe(tb); st.markdown('**Price forecast accuracy (test, same evaluable rows, errors in actual rupees)**'); st.dataframe(csv('price_representation_comparison.csv').query('split=="test"').round(3))
        st.markdown('**Demand under each representation (test; Sold Qty target)**'); st.dataframe(csv('demand_price_mode_comparison.csv').round(3)); st.markdown('**Weather contribution**'); st.dataframe(csv('weather_contribution_actual_vs_detrended.csv').round(3))
        st.markdown('**Weather-price identification**'); st.dataframe(csv('weather_price_identification_summary.csv').round(3)); st.markdown('**Price-demand relationship**'); st.dataframe(csv('price_demand_actual_vs_detrended.csv').round(4))
        st.markdown('**Store / item level**'); st.dataframe(csv('price_accuracy_by_store_item_actual_vs_detrended.csv').round(3)); st.dataframe(csv('demand_by_store_item_actual_vs_detrended.csv').round(3)); st.markdown('**Trend method selection (validation)**'); st.dataframe(csv('trend_method_selection.csv').round(3)); st.json(__import__('json').load(open(O+'price_trend_config.json')) if os.path.exists(O+'price_trend_config.json') else {})
