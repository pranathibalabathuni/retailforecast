"""Smoke test: executes dashboard.py end-to-end with a minimal stub of streamlit/plotly (so the dashboard logic can be checked without a browser).
It verifies the data/forecast/inventory logic runs without exceptions; it does NOT test the real rendering. Real Streamlit must be tested by the user."""
import sys, types, runpy, datetime
from unittest.mock import MagicMock
class Ctx:
    def __enter__(s): return s
    def __exit__(s,*a): return False
    def __getattr__(s,n): return lambda *a,**k: MagicMock()
class ST:
    sidebar=None
    def __init__(s,overrides=None): s.ov=overrides or {}; s.calls=[]
    def _noop(s,*a,**k): s.calls.append('noop'); return MagicMock()
    def __getattr__(s,n):
        if n in('set_page_config','title','caption','header','subheader','markdown','write','json','dataframe','plotly_chart','metric','image','info','warning','error','download_button'): return s._noop
        raise AttributeError(n)
    def selectbox(s,label,options,index=0,**k): options=list(options); return s.ov.get(label,options[index])
    def radio(s,label,options,index=0,**k): return s.ov.get(label,list(options)[index])
    def slider(s,label,mn,mx,value=None,**k): return s.ov.get(label,value if value is not None else mn)
    def date_input(s,label,value=None,**k): return s.ov.get(label,value)
    def number_input(s,label,min_value=0.0,value=0.0,**k): return s.ov.get(label,value)
    def checkbox(s,label,value=False,**k): return s.ov.get(label,value)
    def button(s,label,**k): return s.ov.get(label,False)
    def columns(s,n): n=n if isinstance(n,int) else len(n); return [Ctx() for _ in range(n)]
    def tabs(s,names): return [Ctx() for _ in names]
    def cache_data(s,*a,**k): return a[0] if a and callable(a[0]) else (lambda f:f)
    cache_resource=cache_data
def run(overrides=None):
    st=ST(overrides); st.sidebar=st; m=types.ModuleType('streamlit')
    for n in dir(st):
        if not n.startswith('__'): setattr(m,n,getattr(st,n))
    for n in ['set_page_config','title','caption','header','subheader','markdown','write','json','dataframe','plotly_chart','metric','image','info','warning','error','download_button']: setattr(m,n,st._noop)
    m.sidebar=st; sys.modules['streamlit']=m
    for n in ['plotly','plotly.express','plotly.graph_objects']: sys.modules[n]=MagicMock()
    sys.modules['plotly'].express=sys.modules['plotly.express']; sys.modules['plotly'].graph_objects=sys.modules['plotly.graph_objects']
    runpy.run_path('dashboard.py'); return len(st.calls)
if __name__=='__main__':
    print('default (Actual) run ok:',run())
    print('Detrended mode run ok:',run({'Select Price Representation':'Positive Adjusted Detrended Price'}))
    print('Compare-both run ok:',run({'Select Price Representation':'Compare both side by side','Run price scenarios':True}))
    print('back-test origin + scenarios + inventory run ok:',run({'Forecast start date':datetime.date(2026,6,1),'Forecast horizon (days)':14,'Weather scenario':'Hot (+3 C, drier)','Price scenario':'MRP +5%','Run price scenarios':True,'I have a VERIFIED on-hand quantity':True,'Verified on-hand quantity':20.0}))
