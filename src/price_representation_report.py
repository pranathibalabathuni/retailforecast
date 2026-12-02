"""Builds the dedicated comparison table (Actual Price vs Positive Adjusted Detrended Price), narrative answers (computed from results only) and the Word report."""
import numpy as np, pandas as pd, json, os
from docx import Document
from docx.shared import Inches, Pt
from config import O
csv=lambda n: pd.read_csv(O+n) if os.path.exists(O+n) else pd.DataFrame()
HZ=[1,7,14,30]; ACT='Actual price'; DET='Positive adjusted detrended'
pc=csv('price_representation_comparison.csv'); dpm=csv('demand_price_mode_comparison.csv'); wc=csv('weather_contribution_actual_vs_detrended.csv'); pd_=csv('price_demand_actual_vs_detrended.csv'); wi=csv('weather_price_identification_summary.csv')
pa=csv('price_accuracy_by_store_item_actual_vs_detrended.csv'); db=csv('demand_by_store_item_actual_vs_detrended.csv'); pt=csv('demand_representation_paired_tests.csv'); tm=csv('trend_method_selection.csv'); cons=csv('price_adjustment_constants.csv'); rd=csv('price_representation_dataset.csv'); cfg=json.load(open(O+'price_trend_config.json'))
def best_price(h,rep):
    v=pc[(pc.split=='validation')&(pc.horizon==h)&(pc.representation==rep)]; m=v.loc[v.MAE.idxmin(),'model']; t=pc[(pc.split=='test')&(pc.horizon==h)&(pc.representation==rep)&(pc.model==m)].iloc[0]; return m,t
rows=[]; N={}
for h in HZ:
    ma,ta=best_price(h,ACT); md,td=best_price(h,DET); N[h]=dict(ma=ma,md=md,ta=ta,td=td)
    for k,lab in [('MAE','Price MAE (Rs)'),('RMSE','Price RMSE (Rs)'),('WAPE','Price WAPE (%)'),('Bias_pct','Price forecast bias (%)')]: rows.append([lab,h,ta[k],td[k],f'{ma} | {md}'])
def dem(h,label_start,pin):
    r=dpm[(dpm.horizon==h)&dpm.variant.str.startswith(label_start)&dpm.price_input.str.startswith(pin)]; return r.iloc[0] if len(r) else None
for h in HZ:
    for lab,(a,ap),(b,bp) in [('Demand, planned price = PREDICTED price',('A1','predicted'),('B1','predicted')),('Demand, history-only price features',('A0','none'),('B3 ','none'))]:
        ra,rb=dem(h,a,ap),dem(h,b,bp)
        if ra is None or rb is None: continue
        for k in ['MAE','RMSE','WAPE']: rows.append([f'{lab}: {k}'+(' (%)' if k=='WAPE' else ''),h,ra[k],rb[k],'HistGB-Poisson | HistGB-Poisson'])
for h in HZ:
    for lab,g in wc[wc.horizon==h].groupby('comparison'):
        a=g.iloc[0]; rows.append([f'Weather contribution (WAPE pts gained by adding weather): {lab.split(":")[0]}',h,a.WAPE_improvement_pts if lab.startswith('Actual') else np.nan,a.WAPE_improvement_pts if lab.startswith('Detrended') else np.nan,f'CI95 [{a.CI95_lo:.2f}, {a.CI95_hi:.2f}]'])
# merge weather contribution rows into single row per horizon
T=pd.DataFrame(rows,columns=['Evaluation Area','Horizon (days)','Actual Price','Positive Adjusted Detrended Price','Model(s) / note'])
w=T[T['Evaluation Area'].str.startswith('Weather')]; T=T[~T['Evaluation Area'].str.startswith('Weather')]; merged=[]
for h in HZ:
    ww=w[w['Horizon (days)']==h]
    if len(ww)==2: merged.append(['Weather contribution (WAPE points gained by nonlinear weather features)',h,ww['Actual Price'].dropna().iloc[0],ww['Positive Adjusted Detrended Price'].dropna().iloc[0],'; '.join(ww['Model(s) / note'])])
T=pd.concat([T,pd.DataFrame(merged,columns=T.columns)],ignore_index=True)
pr=pd_[pd_.spec.str.startswith('A  ')|pd_.spec.str.startswith('B1')]
if len(pr):
    a=pr[pr.spec.str.startswith('A  ')].iloc[0]; b=pr[pr.spec.str.startswith('B1')].iloc[0]
    T=pd.concat([T,pd.DataFrame([['Price-demand relationship: coefficient of log(Sold) on price (A: log MRP elasticity-type; B: per Rs of detrended price)','all',a.coef,b.coef,f'A CI [{a.ci_lo:.3f},{a.ci_hi:.3f}] p={a.p:.2g}; B CI [{b.ci_lo:.4f},{b.ci_hi:.4f}] p={b.p:.2g} (association, not causal; different units)']],columns=T.columns)],ignore_index=True)
for h in HZ:
    g=pa[(pa.level=='store')&(pa.horizon==h)]; i=pa[(pa.level=='item')&(pa.horizon==h)]
    if len(g): T.loc[len(T)]=[f'Store-level price MAE: stores where detrended is better',h,f'{int((g.MAE_difference_Rs<=0).sum())} of {len(g)} (actual better)',f'{int((g.MAE_difference_Rs>0).sum())} of {len(g)}','']
    if len(i): T.loc[len(T)]=[f'Item-level price MAE: items where detrended is better',h,f'{int((i.MAE_difference_Rs<=0).sum())} of {len(i)} (actual better)',f'{int((i.MAE_difference_Rs>0).sum())} of {len(i)}','']
for h in HZ:
    for lab in db.comparison.unique() if len(db) else []:
        for lvl in ['store','item']:
            g=db[(db.level==lvl)&(db.horizon==h)&(db.comparison==lab)]
            if len(g): T.loc[len(T)]=[f'{lvl.capitalize()}-level demand WAPE ({lab.split(":")[0]}): {lvl}s where detrended is better',h,f'{int((g.improvement_pts<=0).sum())} of {len(g)} (actual better)',f'{int((g.improvement_pts>0).sum())} of {len(g)}','']
T.to_csv(O+'price_representation_report_table.csv',index=False)
# ---------------- narrative (every sentence computed) ----------------
nar=[]
mae_better=[h for h in HZ if N[h]['td'].MAE<N[h]['ta'].MAE]; 
nar.append(('Q1. Which representation gives more accurate price forecasts?', 'On identical test rows the best detrended-mode model (chosen on validation) beat the best actual-mode model in '+(', '.join(f'{h}-day' for h in mae_better) if mae_better else 'none of the')+' horizon(s) by test MAE. '+' '.join(f"{h}d: actual {N[h]['ta'].MAE:.3f} ({N[h]['ma']}) vs detrended {N[h]['td'].MAE:.3f} ({N[h]['md']})." for h in HZ)+' Errors are identical in P-space and in actual rupees because trend and constant cancel in reconstruction, so MAE/RMSE are directly comparable; WAPE uses actual-price denominators in both.'))
if len(wi):
    a=wi[wi.representation.str.startswith('Actual')].iloc[0]; d=wi[wi.representation.str.startswith('Positive')].iloc[0]
    nar.append(('Q2. Does detrending improve the ability to identify weather effects?',f"Weather-price associations (13 weather variables, FDR): actual price index: {int(a.sig_raw)} significant raw, {int(a.sig_partial_dow_trend)} after day-of-week/trend control, {int(a.sig_partial_month)} after month control (max |partial r| with month control {a.max_abs_partial_month:.2f}). Detrended index: {int(d.sig_raw)}, {int(d.sig_partial_dow_trend)}, {int(d.sig_partial_month)} (max {d.max_abs_partial_month:.2f}). "+('Detrending does not reveal additional weather effects once seasonality is controlled.' if d.sig_partial_month<=a.sig_partial_month else 'Detrending reveals more weather-price associations after month control; interpret as association only.')+' For demand, the weather contribution under each representation is in the weather-contribution rows of the table.'))
def pt_row(c,h=None): 
    r=pt[pt.comparison.str.startswith(c)]; return r if h is None else r[r.horizon==h]
if len(pt):
    r=pt_row('planned price, PREDICTED'); r0=pt_row('hist-only: Actual (A0) -> Detrended+trend')
    nar.append(('Q3. Does detrending improve demand prediction?','Paired week-block bootstrap of WAPE improvement (positive = detrended better). With the PREDICTED planned price: '+'; '.join(f"{int(x.horizon)}d {x.WAPE_improvement_pts:+.2f} pts [CI {x.CI95_lo:+.2f}, {x.CI95_hi:+.2f}]"+(' *' if x.significant else '') for x in r.itertuples())+'. History-only features: '+'; '.join(f"{int(x.horizon)}d {x.WAPE_improvement_pts:+.2f} [{x.CI95_lo:+.2f}, {x.CI95_hi:+.2f}]"+(' *' if x.significant else '') for x in r0.itertuples())+'. (* = interval excludes zero.)'))
st_=pa[(pa.level=='store')&(pa.horizon==1)]; it_=pa[(pa.level=='item')&(pa.horizon==1)]
if len(st_): nar.append(('Q4. Which stores and items benefit most from detrending?',f"Price accuracy at 1 day: detrended better in {int((st_.MAE_difference_Rs>0).sum())}/{len(st_)} stores and {int((it_.MAE_difference_Rs>0).sum())}/{len(it_)} items. {'Largest item gains' if (it_.improvement_pct>0).any() else 'No item gained; least-worse items'}: "+', '.join(f"{r.group} ({r.improvement_pct:+.1f}%)" for r in it_.dropna(subset=['improvement_pct']).sort_values('improvement_pct',ascending=False).head(5).itertuples())+'. Largest losses: '+', '.join(f"{r.group} ({r.improvement_pct:+.1f}%)" for r in it_.dropna(subset=['improvement_pct']).sort_values('improvement_pct').head(3).itertuples())+'. Store-level changes: '+', '.join(f"{r.group} {r.improvement_pct:+.1f}%" for r in st_.itertuples())+'. Item-level differences are descriptive and not individually tested.'))
if len(pt):
    r1=pt_row('hist-only: Actual (A0) -> Detrended without trend'); r2=pt_row('trend features: B4')
    nar.append(('Q5. Does the detrended representation remove useful long-term price information?','Removing the trend and NOT supplying it separately (B4) changes WAPE versus the actual-price model (A0) by '+'; '.join(f"{int(x.horizon)}d {x.WAPE_improvement_pts:+.2f} pts [{x.CI95_lo:+.2f}, {x.CI95_hi:+.2f}]" for x in r1.itertuples())+' (positive = detrended better). A negative value would mean useful long-term price information was lost.'))
    nar.append(('Q6. Does retaining the trend as a separate feature improve results?','Adding the trend features (B3 vs B4, history-only): '+'; '.join(f"{int(x.horizon)}d {x.WAPE_improvement_pts:+.2f} [{x.CI95_lo:+.2f}, {x.CI95_hi:+.2f}]"+(' *' if x.significant else '') for x in r2.itertuples())+'. With planned price (B1 vs B2): '+'; '.join(f"{int(x.horizon)}d {x.WAPE_improvement_pts:+.2f} [{x.CI95_lo:+.2f}, {x.CI95_hi:+.2f}]"+(' *' if x.significant else '') for x in pt_row('trend features with planned P').itertuples())+'.'))
json.dump(nar,open(O+'price_representation_narrative.json','w'),indent=1)
# ---------------- Word report ----------------
doc=Document(); doc.styles['Normal'].font.name='Calibri'; doc.styles['Normal'].font.size=Pt(10.5)
def table(df,fmt=3,maxrows=80,font=7):
    if df is None or len(df)==0: doc.add_paragraph('(not available)'); return
    df=df.head(maxrows); t=doc.add_table(rows=1,cols=len(df.columns)); t.style='Table Grid'
    for i,c in enumerate(df.columns): t.rows[0].cells[i].text=str(c)
    for _,r in df.iterrows():
        cells=t.add_row().cells
        for i,v in enumerate(r): cells[i].text=(f'{v:.{fmt}f}' if isinstance(v,(float,np.floating)) else str(v))
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for run in p.runs: run.font.size=Pt(font)
    doc.add_paragraph()
doc.add_heading('Price Representation Comparison: Actual Price vs Positive Adjusted Detrended Price',0)
doc.add_paragraph('Positive adjusted detrended price is a transformed analytical representation, not the market price. All revenue, business-facing prices and reconstructed forecasts are in actual-price units. Results below are computed on the identical chronological split (train 2024-01..2025-12, validation 2026-01..04, test 2026-05..08).')
doc.add_heading('1. Method',1)
for t in [f"Trend estimation: CAUSAL trend (level and slope at day u use only prices observed on or before u). Candidates compared by chronological validation (HistGB pipeline, reconstructed actual-price MAE averaged over 1/7/14-day horizons): rolling mean 90d, linear regression 90d, linear regression 180d, damped Holt. Selected: {cfg['method']}. STL decomposition was not used (statsmodels was not used; a standard two-sided STL would also use future prices at the forecast origin).",
 'Extrapolation: for origin o and horizon k the trend forecast is TF = level_o + slope_o x k (damped sum for Holt). It is recomputed from data up to the origin in training, validation, test and deployment, so the procedure is reproducible.',
 'Detrended target: raw detrended = actual MRP - trend forecast made at the origin. Positive adjusted detrended price P = raw detrended + c, c = max(0, 0.01 - minimum training raw detrended), computed per store-item series from TRAINING rows only (history and targets of all horizons), then frozen. Series without training data use the item-level, then global, training minimum (recorded in price_adjustment_constants.csv).',
 'Reconstruction: detrended_hat = P_hat - c; actual_hat = TF + detrended_hat. P is modelled as a residual on persistence (P_hat = last P + f(x)), the analogue of the log-ratio target used in actual mode; models: HistGB, RandomForest, Ridge-ARX and persistence baselines (SARIMA/SARIMAX/XGBoost/CatBoost/LightGBM/LSTM were not run for the reported results).',
 'Validation/test/forecast data are NEVER shifted independently: because the constant is frozen, some held-out values can fall below the training minimum and give P <= 0. Those are counted and flagged (not clipped). Reconstructed prices <= 0 are flagged, not replaced.']: doc.add_paragraph(t,style='List Bullet')
doc.add_heading('2. Trend method selection (validation)',1); table(tm.round(3))
doc.add_heading('3. Adjustment constants and positivity',1)
if len(cons): doc.add_paragraph(f"{len(cons)} series; constant: median {cons.adjustment_constant.median():.2f}, max {cons.adjustment_constant.max():.2f}; source counts: {cons.constant_source.value_counts().to_dict()}.")
if len(rd): g=rd.groupby('Split').P_positive.mean(); doc.add_paragraph('Share of observed rows with P > 0: '+', '.join(f'{k} {v*100:.1f}%' for k,v in g.items())+'. Training is 100% by construction; held-out rows below the training minimum are flagged.')
doc.add_heading('4. Comparison table (identical test period)',1); table(T,font=6)
doc.add_heading('5. Answers to the research questions',1)
for q,a in nar: doc.add_paragraph(q).runs[0].bold=True; doc.add_paragraph(a)
doc.add_heading('6. Detail tables',1)
for nm,t_ in [('Price accuracy, both representations (test, same rows)',pc[pc.split=='test'].round(3)),('Demand under each representation',dpm.round(3)),('Paired bootstrap tests (demand)',pt.round(3)),('Weather contribution',wc.round(3)),('Weather-price identification',wi.round(3)),('Price-demand relationship',pd_.round(4))]:
    doc.add_heading(nm,2); table(t_,font=6)
for f in ['demand_actual_vs_predicted.png']: pass
doc.add_heading('7. Limitations',1)
for t in ['Weather scenarios (hot/rainy/dry) are available in Actual-price mode only; detrended mode uses strict observed weather.','Scenario analysis in detrended mode multiplies P (as specified); a +x% move in P is not a +x% move in actual price, so the implied MRP change is reported.','Elasticity-type coefficients are associations on list prices (not causal). Coefficients for log MRP (actual) and per-Rs P (detrended) are in different units.','Item/store differences are descriptive.','Held-out rows with P <= 0 exist (frozen constants).']: doc.add_paragraph(t,style='List Bullet')
doc.save(O+'Price_Representation_Comparison_Report.docx'); print(T.round(3).to_string(index=False)[:6000]); [print('\n',q,'\n',a) for q,a in nar]
