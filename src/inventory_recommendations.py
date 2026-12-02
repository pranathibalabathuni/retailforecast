"""Part 16: inventory recommendations. Uses calculated inventory SEPARATELY from the demand model.
Opening stock is UNKNOWN in the source data; absolute stock is never assumed zero and negative balances are never silently floored.
Shortage/excess vs on-hand stock is computed ONLY if the user supplies a VERIFIED on-hand quantity."""
import numpy as np, pandas as pd
from scipy import stats
from config import O
from functools import lru_cache
@lru_cache(maxsize=1)
def _inv(p): return pd.read_pickle(p)
@lru_cache(maxsize=8)
def _val(horizon_bucket):
    T=pd.read_pickle(O+f'demand_predictions_h{horizon_bucket}.pkl'); return T[(T.split=='validation')&(T.y_sold>=0)]
def error_sigma(item,horizon_bucket):
    v=_val(horizon_bucket); col=[c for c in v.columns if c.startswith('pred_HistGB')][0]
    g=v[v.item==item]; e=(g[col]-g.y_sold); return float(e.std()) if len(g)>=30 else float((v[col]-v.y_sold).std())
def recommend(F,lead_time=2,service_level=0.90,verified_on_hand=None,inv_pkl=O+'inventory.pkl',recent_supply_days=28):
    """F: forecast table from Forecaster.forecast (one store-item). Returns dict + daily table."""
    store,item=F.Store.iloc[0],F.Item.iloc[0]; z=stats.norm.ppf(service_level); k=min(lead_time,len(F)); hb=1 if k<=1 else 7 if k<=7 else 14
    sig=error_sigma(item,hb); ss=z*sig*np.sqrt(max(lead_time,1)); dem=F.Predicted_Demand.values; hi=F.Upper_Demand_Bound.values
    inv=_inv(inv_pkl); g=inv[(inv.Store==store)&(inv['Item Name']==item)].sort_values('Date'); last=g.iloc[-1]
    recent=g[g.Date>=g.Date.max()-pd.Timedelta(days=recent_supply_days)]; avg_sup=float(recent['Supply Qty'].mean()); avg_sold=float(recent['Sold Qty'].clip(lower=0).mean())
    out=dict(Store=store,Item=item,Opening_Stock_Status='UNKNOWN (pre-dataset stock not recorded)',Last_record_date=str(last.Date.date()),
             Last_cum_known_movement_since_gap_free_segment_start=float(last['Cum Known Movement (segment)']),Inferred_min_opening_estimate_for_segment=float(last['Inferred Min Opening Stock For Segment (ESTIMATE)']),
             Lead_time_days=lead_time,Service_level=service_level,Safety_stock=float(ss),Forecast_demand_total=float(dem.sum()),Forecast_demand_during_lead_time=float(dem[:k].sum()),
             Gross_supply_requirement_horizon=float(dem.sum()+ss),Recent_avg_daily_supply=avg_sup,Recent_avg_daily_sold=avg_sold)
    D=F[['Date','Predicted_Demand','Lower_Demand_Bound','Upper_Demand_Bound']].copy(); D['Cumulative_Forecast_Demand']=D.Predicted_Demand.cumsum()
    if verified_on_hand is None:
        out['Absolute_Availability_Status']='CANNOT BE DETERMINED - supply a verified on-hand quantity to compute shortages/excess'
        out['Net_additional_supply_required']='unknown (needs verified stock)'; out['Potential_shortage']='unknown'; out['Potential_excess']='unknown'
        out['Supply_vs_demand_run_rate']=('supply running ABOVE sales' if avg_sup>avg_sold*1.1 else 'supply running BELOW sales' if avg_sup<avg_sold*0.95 else 'supply ~ sales')+f' (last {recent_supply_days}d records: supply {avg_sup:.2f}/day vs sold {avg_sold:.2f}/day)'
    else:
        D['Projected_Balance_no_new_supply']=verified_on_hand-D.Cumulative_Forecast_Demand; D['Projected_Balance_high_demand']=verified_on_hand-hi.cumsum()
        need=max(0.0,dem[:k].sum()+ss-verified_on_hand); first_short=D.loc[D.Projected_Balance_no_new_supply<0,'Date']; 
        out.update(Absolute_Availability_Status='Computed from USER-SUPPLIED verified on-hand quantity',Verified_on_hand=float(verified_on_hand),Net_additional_supply_required=float(max(0.0,dem.sum()+ss-verified_on_hand)),Reorder_qty_to_cover_lead_time=float(need),
                   Potential_shortage=('first shortage on '+str(first_short.iloc[0].date()) if len(first_short) else 'none within horizon (central forecast)'),Potential_excess=float(max(0.0,verified_on_hand-(dem.sum()+ss))))
    return out,D
