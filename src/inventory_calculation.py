"""Phase 2b: inventory tracking, kept fully separate from demand modelling.
Opening stock is UNKNOWN for every store-item series (never assumed 0). We track cumulative KNOWN movement
(Supply - Net Sold) from the first observed date. Any 'minimum opening stock' is an INFERRED estimate, clearly labelled."""
import pandas as pd, numpy as np
from config import O
from data_loader import load_raw
OUT=''+O+''

def build_inventory(df: pd.DataFrame):
    df = df.sort_values(['Store','Item Name','Date']).reset_index(drop=True)
    g = df.groupby(['Store','Item Name'], sort=False)
    df['Original Sold Qty'] = df['Sold Qty']
    df['Negative Sales Flag'] = (df['Sold Qty']<0).astype(int)
    # Base case: negatives preserved as-is (arithmetically an inflow); NOT converted to positive demand.
    df['Net Sold Qty'] = df['Original Sold Qty']
    df['Adjustment Classification'] = np.where(df['Negative Sales Flag']==1,'UNVERIFIED_NEGATIVE_ADJUSTMENT','NONE')
    df['prev_gap_days'] = g['Date'].diff().dt.days
    df['First Record Of Series'] = g.cumcount()==0
    df['Initial Stock Status'] = np.where(df['First Record Of Series'],'PRE_DATASET_STOCK_UNKNOWN','CARRIED_FROM_PRIOR_RECORD')
    df['Gap Before Record'] = (df['prev_gap_days']>1)
    # segments: a new segment starts at first record and after every missing-date gap (movement on missing days unknown)
    df['Segment'] = (df['First Record Of Series'] | df['Gap Before Record']).groupby([df['Store'],df['Item Name']]).cumsum()
    df['Net Movement'] = df['Supply Qty'] - df['Net Sold Qty']
    # alt scenario: negatives treated as zero adjustment (excluded from inventory inflow)
    df['Net Movement (neg excluded)'] = df['Supply Qty'] - df['Sold Qty'].clip(lower=0)
    keys=['Store','Item Name','Segment']
    df['Cum Known Movement (series)'] = g['Net Movement'].cumsum()
    df['Cum Known Movement (segment)'] = df.groupby(keys)['Net Movement'].cumsum()
    df['Cum Known Movement (segment, neg excluded)'] = df.groupby(keys)['Net Movement (neg excluded)'].cumsum()
    # Absolute stock columns: unknown by design
    df['Opening Stock'] = np.nan
    df['Availability'] = np.nan
    df['Closing Availability'] = np.nan
    df['Opening Stock Display'] = 'UNKNOWN'
    # Reconciliation: minimum opening stock U0 (>=0) so that stock never goes negative *within a gap-free segment*.
    seg_min = df.groupby(keys)['Cum Known Movement (segment)'].transform('min')
    seg_min_alt = df.groupby(keys)['Cum Known Movement (segment, neg excluded)'].transform('min')
    df['Inferred Min Opening Stock For Segment (ESTIMATE)'] = (-seg_min).clip(lower=0)
    df['Inferred Min Opening Stock (neg excluded, ESTIMATE)'] = (-seg_min_alt).clip(lower=0)
    # Stockout-censoring flag (possible): sold >= supply and supply>0 on a day w/ no known buffer -> only a *possibility*
    df['Possible Stockout Censored'] = ((df['Sold Qty']>=df['Supply Qty']) & (df['Sold Qty']>0)).astype(int)
    def recon(r):
        if r['Negative Sales Flag']==1: return 'FLAGGED_NEGATIVE_UNVERIFIED'
        if r['First Record Of Series']: return 'UNKNOWN_OPENING_BASELINE'
        if r['Gap Before Record']: return 'CHAIN_BROKEN_MISSING_DATES'
        return 'CHAIN_CONTINUOUS_ABS_STOCK_UNKNOWN'
    df['Inventory Reconciliation Status'] = df.apply(recon,axis=1) if len(df)<0 else np.select(
        [df['Negative Sales Flag']==1, df['First Record Of Series'], df['Gap Before Record']],
        ['FLAGGED_NEGATIVE_UNVERIFIED','UNKNOWN_OPENING_BASELINE','CHAIN_BROKEN_MISSING_DATES'],
        'CHAIN_CONTINUOUS_ABS_STOCK_UNKNOWN')
    # Series-level summary
    s = df.groupby(['Store','Item Name']).agg(first_date=('Date','min'), last_date=('Date','max'), records=('Date','size'),
        total_supply=('Supply Qty','sum'), total_sold=('Sold Qty','sum'), neg_records=('Negative Sales Flag','sum'),
        gaps=('Gap Before Record','sum'), segments=('Segment','max'),
        zero_sold_records=('Sold Qty',lambda x:(x==0).sum()), zero_supply_records=('Supply Qty',lambda x:(x==0).sum()),
        min_opening_est_max_over_segments=('Inferred Min Opening Stock For Segment (ESTIMATE)','max'))
    s['calendar_span_days']=(s.last_date-s.first_date).dt.days+1
    s['missing_calendar_days']=s.calendar_span_days-s.records
    s['record_coverage_pct']=(100*s.records/s.calendar_span_days).round(1)
    s['net_known_movement_series']=s.total_supply-s.total_sold
    return df, s.reset_index()

if __name__=='__main__':
    df=load_raw(); inv,s=build_inventory(df)
    inv.drop(columns=['prev_gap_days']).to_pickle(OUT+'inventory.pkl'); s.to_csv(OUT+'inventory_series_summary.csv',index=False)
    print(inv['Inventory Reconciliation Status'].value_counts())
    print('series',len(s),' segments total',int(s.segments.sum()))
    print('records w/ gap before:',int(inv['Gap Before Record'].sum()))
    print('gap-length dist:',inv.loc[inv['Gap Before Record'],'prev_gap_days'].describe().round(1).to_dict())
    print('missing calendar days total:',int(s.missing_calendar_days.sum()),'coverage mean',s.record_coverage_pct.mean().round(1))
    print('series where net known movement (supply-sold) <0:',int((s.net_known_movement_series<0).sum()),'of',len(s))
    print('series needing inferred opening >0 in some segment:',int((s.min_opening_est_max_over_segments>0).sum()))
    print(s.min_opening_est_max_over_segments.describe().round(1).to_dict())
    print('stockout-censor candidate rows:',int(inv['Possible Stockout Censored'].sum()),' of rows w/ supply>0:',int((inv['Supply Qty']>0).sum()))
    print('sold>supply rows:',int((inv['Sold Qty']>inv['Supply Qty']).sum()))
