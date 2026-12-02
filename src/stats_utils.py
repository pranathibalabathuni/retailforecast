import numpy as np, pandas as pd
from scipy import stats
def bh_fdr(p):
    p=np.asarray(p,float); n=len(p); o=np.argsort(p); r=np.empty(n); 
    q=p[o]*n/(np.arange(n)+1); q=np.minimum.accumulate(q[::-1])[::-1]; r[o]=np.minimum(q,1); return r
def ols_cluster(y,X,groups):
    """OLS with CR1 cluster-robust covariance. Returns beta, se, cov, resid."""
    X=np.asarray(X,float); y=np.asarray(y,float); n,k=X.shape
    XtX_inv=np.linalg.pinv(X.T@X); b=XtX_inv@(X.T@y); e=y-X@b
    g,inv=np.unique(groups,return_inverse=True); G=len(g)
    S=np.zeros((G,k)); np.add.at(S,inv,X*e[:,None])
    meat=S.T@S; c=(G/(G-1))*((n-1)/(n-k)); V=c*XtX_inv@meat@XtX_inv
    return b,np.sqrt(np.clip(np.diag(V),0,None)),V,e,G
def wald_F(b,V,idx,G):
    idx=list(idx); bb=b[idx]; VV=V[np.ix_(idx,idx)]; q=len(idx)
    W=float(bb@np.linalg.pinv(VV)@bb); F=W/q; p=1-stats.f.cdf(F,q,G-1); return F,p,q
def within(df_vals,groups):
    """subtract group means (absorbs fixed effects)"""
    a=pd.DataFrame(df_vals); return (a-a.groupby(groups).transform('mean')).values
def fisher_ci(r,n,alpha=0.05):
    r=np.clip(r,-0.9999,0.9999); z=np.arctanh(r); se=1/np.sqrt(max(n-3,1)); zc=stats.norm.ppf(1-alpha/2)
    return np.tanh(z-zc*se),np.tanh(z+zc*se)
def ar1(x):
    x=np.asarray(x,float); x=x-x.mean(); return float((x[1:]*x[:-1]).sum()/(x*x).sum())
def n_eff(x,y):
    a,b=ar1(x),ar1(y); n=len(x); return max(n*(1-a*b)/(1+a*b),5)
