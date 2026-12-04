"""Reusable functions for the study-style regularized CCA workflow."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def rank_gaussianize(a):
    """Column-wise inverse-normal rank transform."""
    a=np.asarray(a,float); out=np.empty_like(a)
    for j in range(a.shape[1]):
        r=rankdata(a[:,j], method="average"); out[:,j]=norm.ppf((r-.5)/len(r))
    return out

def robust_z(a):
    med=np.median(a); mad=np.median(np.abs(a-med))
    return np.zeros_like(a) if mad == 0 else .67448975*(a-med)/mad

def covariate_matrix(df, columns):
    """Median/mode imputation followed by one-hot encoding."""
    x=df[columns].copy()
    for c in columns:
        if pd.api.types.is_numeric_dtype(x[c]): x[c]=x[c].fillna(x[c].median())
        else:
            mode=x[c].mode(dropna=True); x[c]=x[c].fillna(mode.iloc[0] if len(mode) else "missing")
    return pd.get_dummies(x, drop_first=True, dtype=float).to_numpy(float)

def residualize(x, c):
    design=np.column_stack([np.ones(len(c)), c])
    return x-design@np.linalg.lstsq(design,x,rcond=None)[0]

@dataclass
class CCAFit:
    wx: np.ndarray; wy: np.ndarray; correlations: np.ndarray

def fit_ridge_cca(x, y, alpha_x, alpha_y, n_modes=1):
    """Ridge CCA using regularized within-set covariance matrices."""
    x=x-x.mean(0); y=y-y.mean(0); n=len(x)
    sxx=x.T@x/(n-1)+alpha_x*np.eye(x.shape[1])
    syy=y.T@y/(n-1)+alpha_y*np.eye(y.shape[1]); sxy=x.T@y/(n-1)
    m=np.linalg.pinv(sxx)@sxy@np.linalg.pinv(syy)@sxy.T
    vals, vecs=np.linalg.eigh((m+m.T)/2); order=np.argsort(vals)[::-1][:n_modes]
    wx=vecs[:,order]; wy=np.linalg.pinv(syy)@sxy.T@wx
    rs=[]
    for k in range(wx.shape[1]):
        u=x@wx[:,k]; v=y@wy[:,k]
        r=np.corrcoef(u,v)[0,1]
        if r < 0: wy[:,k]*=-1; r=-r
        rs.append(r)
    return CCAFit(wx,wy,np.asarray(rs))

def corr_columns(features, score):
    return np.array([np.corrcoef(features[:,j], score)[0,1] for j in range(features.shape[1])])

def repeated_cv(x,y,alphas_x,alphas_y,repeats,test_fraction,rng):
    """Select penalties by mean held-out LV1 correlation across random 80/20 splits."""
    rows=[]; n=len(x); ntest=max(2,int(round(n*test_fraction)))
    splits=[]
    for _ in range(repeats):
        ix=rng.permutation(n); splits.append((ix[ntest:],ix[:ntest]))
    for ax in alphas_x:
        for ay in alphas_y:
            values=[]
            for tr,te in splits:
                f=fit_ridge_cca(x[tr],y[tr],ax,ay)
                values.append(np.corrcoef(x[te]@f.wx[:,0],y[te]@f.wy[:,0])[0,1])
            rows.append({"alpha_x":ax,"alpha_y":ay,"mean_test_r":np.nanmean(values),
                         "sd_test_r":np.nanstd(values,ddof=1)})
    return pd.DataFrame(rows).sort_values(["mean_test_r","alpha_x","alpha_y"],ascending=[False,True,True])

def prepare_pca(x, settings):
    if not settings.get("enabled",False): return x, None
    n=settings.get("n_components")
    if n is None: raise ValueError("Enabled PCA requires n_components in this public example")
    p=PCA(n_components=int(n)); return p.fit_transform(x),p
