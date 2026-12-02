"""Phase 2a: investigate all negative Sold Qty records (never deleted / abs'd / zeroed)."""
from config import O
import pandas as pd, numpy as np
from data_loader import load_raw

def build_negative_report(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(['Store','Item Name','Date']).reset_index(drop=True)
    g = df.groupby(['Store','Item Name'])
    df['prev_date'] = g['Date'].shift(1); df['next_date'] = g['Date'].shift(-1)
    df['prev_supply'] = g['Supply Qty'].shift(1); df['prev_sold'] = g['Sold Qty'].shift(1)
    df['next_supply'] = g['Supply Qty'].shift(-1); df['next_sold'] = g['Sold Qty'].shift(-1)
    # cumulative KNOWN movement (supply - net sold) from first observed row; absolute stock unknown
    df['cum_known_movement'] = g.apply(lambda x: (x['Supply Qty']-x['Sold Qty']).cumsum()).reset_index(level=[0,1],drop=True)
    df['prev_cum_known_movement'] = g['cum_known_movement'].shift(1)
    first = g['Date'].transform('min')
    neg = df[df['Sold Qty']<0].copy()
    rows=[]
    for i,r in neg.iterrows():
        first_date = r.Date==first[i]
        prev_adj = (r.Date-r.prev_date).days==1 if pd.notna(r.prev_date) else False
        next_adj = (r.next_date-r.Date).days==1 if pd.notna(r.next_date) else False
        neg_abs=-r['Sold Qty']
        # evidence: supply same day or following day, positive prior sales (can be reversed), etc.
        ev=[]
        if r['Supply Qty']==0: ev.append('no supply recorded on the day (not a supply-side data entry)')
        if prev_adj and r.prev_sold>=neg_abs: ev.append(f'prior-day sold {int(r.prev_sold)} >= returned qty {int(neg_abs)} (consistent with a reversal of a recent sale)')
        elif prev_adj: ev.append(f'prior-day sold {int(r.prev_sold)} < returned qty {int(neg_abs)} (cannot be fully a next-day reversal)')
        if not prev_adj: ev.append('no record on the previous calendar day (gap)')
        cls = 'UNVERIFIED_NEGATIVE_ADJUSTMENT'
        if prev_adj and r.prev_sold>=neg_abs and r['Supply Qty']==0:
            cls='PROBABLE_RETURN_UNCONFIRMED'   # still not confirmed; retained as inflow in sensitivity scenario only
        rows.append(dict(Store=r.Store, Item=r['Item Name'], Date=r.Date.date(),
            Original_Sold_Qty=r['Sold Qty'], MRP=r.MRP, Prev_Date=r.prev_date.date() if pd.notna(r.prev_date) else None,
            Prev_Supply=r.prev_supply, Prev_Sold=r.prev_sold,
            Prev_Closing_Availability='UNKNOWN (opening stock not observed)',
            Prev_Cumulative_Known_Movement=r.prev_cum_known_movement,
            Current_Supply=r['Supply Qty'], Next_Date=r.next_date.date() if pd.notna(r.next_date) else None,
            Next_Supply=r.next_supply, Next_Sold=r.next_sold,
            Negative_Sales_Flag=1, Is_First_Dataset_Date_of_Series=first_date,
            Case='A_first_date' if first_date else 'B_within_dataset',
            Adjustment_Classification=cls, Explanation='; '.join(ev)+'. Meaning not confirmed by source data; original quantity preserved.'))
    return pd.DataFrame(rows)

if __name__=='__main__':
    df=load_raw(); rep=build_negative_report(df)
    rep.to_csv(''+O+'negative_sales_investigation.csv',index=False)
    print(len(rep)); print(rep.Case.value_counts()); print(rep.Adjustment_Classification.value_counts())
    print(rep.Original_Sold_Qty.value_counts()); print(rep.Item.value_counts().head(8))
    print(rep[['Store','Item','Date','Original_Sold_Qty','Prev_Sold','Current_Supply','Next_Supply','Next_Sold']].head(8).to_string())
