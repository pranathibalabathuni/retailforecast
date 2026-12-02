"""Part 15: HYPOTHETICAL price scenarios (current, +/-5%, +/-10%). Two methods side by side:
(1) model-based: the planned-price demand model re-run with MRP scaled (reflects whatever the model learned; may be flat if the model learned little price response)
(2) elasticity-based: demand x (price multiplier)^e using the within-series log-log ASSOCIATION from price_demand_analysis.py (item-level, else pooled).
NOT causal: MRP is a list price, not a randomised or verified transaction price."""
import numpy as np, pandas as pd
from forecasting import Forecaster, WEATHER_SCENARIOS
from config import O
LEVELS={'Current predicted MRP':1.0,'MRP +5%':1.05,'MRP -5%':0.95,'MRP +10%':1.10,'MRP -10%':0.90}
def elasticity_for(item):
    I=pd.read_csv(O+'price_elasticity_by_item.csv'); r=I[I.name==item]
    if len(r): return float(r.elasticity.iloc[0]),'item-level association'
    return float(pd.read_csv(O+'price_demand_pooled.csv').elasticity.iloc[0]),'pooled association (item not estimated)'
def semi_elasticity_detrended():
    t=pd.read_csv(O+'price_demand_actual_vs_detrended.csv'); r=t[t.spec.str.startswith('B1')]; return float(r.coef.iloc[0])
def price_scenarios(fc:Forecaster,store,item,origin=None,horizon=14,weather=WEATHER_SCENARIOS[0],price_mode='actual'):
    """price_mode 'actual': multiplier applies to the predicted MRP. 'detrended': multiplier applies to the POSITIVE ADJUSTED DETRENDED price P (trend kept separate);
    the scenario is reconstructed to actual price (trend + P - c) before revenue. A +x% move in P is NOT a +x% move in MRP; the implied MRP change is shown."""
    e,src=elasticity_for(item); base=None; rows=[]; be=semi_elasticity_detrended() if price_mode=='detrended' else None
    for nm,m in LEVELS.items():
        F=fc.forecast(store,item,origin,horizon,price_mult=m,weather=weather,price_mode=price_mode)
        if base is None: base=F
        if price_mode=='detrended':
            dP=(base.Predicted_P.values*(m-1)); dem_el=base.Predicted_Demand.values*np.exp(be*dP); src='pooled semi-elasticity per Rs of detrended price (association)'; e=be
        else: dem_el=base.Predicted_Demand.values*(m**e)
        rows.append(dict(Scenario=(nm.replace('MRP','P (detrended)').replace('Current predicted P (detrended)','Current predicted P') if price_mode=='detrended' else nm),Price_multiplier=m,Avg_MRP=F.Scenario_MRP.mean(),Model_Total_Demand=F.Predicted_Demand.sum(),Model_Total_Revenue=F.Expected_Revenue.sum(),
                         Elasticity_Total_Demand=dem_el.sum(),Elasticity_Total_Revenue=((base.Predicted_MRP.values+(base.Predicted_P.values*(m-1) if price_mode=='detrended' else base.Predicted_MRP.values*(m-1)))*dem_el).sum(),Implied_MRP_change_pct=(F.Scenario_MRP.sum()/base.Predicted_MRP.sum()-1)*100,Price_Mode=('Positive Adjusted Detrended Price' if price_mode=='detrended' else 'Actual Price'),elasticity_used=e,elasticity_source=src))
    R=pd.DataFrame(rows); b=R.iloc[0]
    for k in ['Model_Total_Demand','Model_Total_Revenue','Elasticity_Total_Demand','Elasticity_Total_Revenue']:
        R[k.replace('Total_','')+'_change_pct']=(R[k]/b[k]-1)*100
    R['label']='HYPOTHETICAL scenario - association-based, not causal'; return R
