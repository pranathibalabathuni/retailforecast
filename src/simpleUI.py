"""Simple forecast dashboard. Run:  streamlit run dashboard_simple.py
Uses the same config / Forecaster / pre-computed outputs as your full dashboard. Nothing is retrained."""
import os, sys, pandas as pd, streamlit as st, plotly.graph_objects as go
sys.path.insert(0, os.path.dirname(__file__))
from config import O

st.set_page_config(page_title='Retail forecast', layout='wide')
ACT = 'Actual Price'


@st.cache_data
def load():
    return pd.read_pickle(O + 'clean.pkl')


@st.cache_resource
def forecaster():
    from forecasting import Forecaster
    return Forecaster()


@st.cache_data(show_spinner='Forecasting...')
def run_forecast(store, item, origin, horizon):
    from forecasting import WEATHER_SCENARIOS
    return forecaster().forecast(store, item, origin, horizon, price_mult=1.0,
                                 weather=WEATHER_SCENARIOS[0], price_mode='actual')


df = load()
last = df.Date.max()

st.title('Retail price & demand forecast')

c1, c2, c3, c4 = st.columns(4)
store = c1.selectbox('Store', sorted(df.Store.unique()))
item = c2.selectbox('Item', sorted(df[df.Store == store]['Item Name'].unique()))
fstart = c3.date_input(
    'Forecast start date',
    value=(last + pd.Timedelta(days=1)).date(),
    min_value=(df.Date.min() + pd.Timedelta(days=60)).date(),
    max_value=(last + pd.Timedelta(days=1)).date(),
    help=f'Data end on {last.date()}. A start date inside the data is a back-test.')
horizon = c4.radio('Horizon (days)', [1, 7, 14, 30], index=1, horizontal=True)

origin = pd.Timestamp(fstart) - pd.Timedelta(days=1)

try:
    F = run_forecast(store, item, origin, horizon)
except Exception as e:
    st.error(str(e))
    st.stop()

if 'Price_Mode' in F:
    F = F[F.Price_Mode == ACT]
if F.empty:
    st.warning('No forecast available for this selection.')
    st.stop()

hist = df[(df.Store == store) & (df['Item Name'] == item) & (df.Date >= origin - pd.Timedelta(days=90))].sort_values('Date')
actual = df[(df.Store == store) & (df['Item Name'] == item) & (df.Date.isin(F.Date))]


def chart(y_hist, y_pred, lo, hi, title, y_actual=None):
    fig = go.Figure()
    fig.add_scatter(x=hist.Date, y=hist[y_hist], name='History')
    fig.add_scatter(x=F.Date, y=F[y_pred], name='Forecast')
    fig.add_scatter(x=F.Date, y=F[hi], name='Upper 90%', line=dict(dash='dot'))
    fig.add_scatter(x=F.Date, y=F[lo], name='Lower 90%', line=dict(dash='dot'))
    if y_actual is not None and not actual.empty:
        fig.add_scatter(x=actual.Date, y=actual[y_actual], name='Actual (back-test)', mode='markers')
    fig.update_layout(title=title)
    return fig


m1, m2, m3 = st.columns(3)
m1.metric('Total predicted demand', f'{F.Predicted_Demand.sum():.1f}')
m2.metric('Avg predicted price (Rs)', f'{F.Predicted_MRP.mean():.2f}')
m3.metric('Expected revenue (Rs)', f'{F.Expected_Revenue.sum():,.0f}')

g1, g2 = st.columns(2)
g1.plotly_chart(chart('Sold Qty', 'Predicted_Demand', 'Lower_Demand_Bound', 'Upper_Demand_Bound',
                      'Demand forecast', 'Sold Qty'), use_container_width=True)
g2.plotly_chart(chart('MRP', 'Predicted_MRP', 'Lower_Price_Bound', 'Upper_Price_Bound',
                      'Price forecast (Rs)', 'MRP'), use_container_width=True)

cols = ['Date', 'Predicted_MRP', 'Predicted_Demand', 'Expected_Revenue',
        'Lower_Price_Bound', 'Upper_Price_Bound', 'Lower_Demand_Bound', 'Upper_Demand_Bound']
st.dataframe(F[[c for c in cols if c in F.columns]].round(2), hide_index=True, use_container_width=True)