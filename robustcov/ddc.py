# Copyright 2026 robustcov contributors
# SPDX-License-Identifier: Apache-2.0
"""DDC, literature adaptation of Rousseeuw & Van den Bossche (2018).
Steps 1--8 and appendix robust primitives; leave-target-out predictions by
 default (paper includes the target among connected predictors). Optional
 include_self reproduces the paper's connected-variable combination rule.
 No automatic transformations, column removal, or iterative reflagging.
"""
import numpy as np
from scipy.stats import chi2
from ._estimator import EstimatorMixin


def _scale(y):
    y=np.asarray(y,float); y=y[np.isfinite(y)]
    if not len(y): raise ValueError('DDC scale requires finite data')
    s=np.median(np.abs(y))
    if s==0: return 0.
    return float(s*np.sqrt(np.mean(np.minimum((y/s)**2,2.5**2))/.845))


def _loc(y):
    y=np.asarray(y,float); y=y[np.isfinite(y)]
    if not len(y): raise ValueError('DDC location requires finite data')
    m=np.median(y); s=np.median(np.abs(y-m))
    if s==0: return float(m)
    w=np.maximum(1-((y-m)/(3*s))**2,0)**2
    return float(w@y/w.sum())


def _corr(x,y,q):
    keep=np.isfinite(x)&np.isfinite(y); x=x[keep]; y=y[keep]
    if len(x)<4:return 0.
    r=np.clip((_scale(x+y)**2-_scale(x-y)**2)/4,-.999,.999)
    good=(x*x-2*r*x*y+y*y)/(1-r*r)<=chi2.ppf(q,2)
    if good.sum()<4 or np.std(x[good])==0 or np.std(y[good])==0:return 0.
    return float(np.corrcoef(x[good],y[good])[0,1])


def _slope(y,x,c):
    keep=np.isfinite(x)&np.isfinite(y)&(x!=0);x=x[keep];y=y[keep]
    if len(x)<3:return 0.
    b=np.median(y/x);r=y-b*x;s=_scale(r)
    k=np.abs(r)<=c*s+np.finfo(float).eps*max(1.,np.max(np.abs(y)))
    den=x[k]@x[k]
    return float(x[k]@y[k]/den) if den>0 else float(b)


def _predict(U,B,W):
    available=np.isfinite(U); z=np.where(available,U,0.)
    den=available.astype(float)@W.T; num=z@(B*W).T
    return np.divide(num,den,out=np.zeros_like(num),where=den>0)


class DDC(EstimatorMixin):
    """Detect deviating cells and impute flagged/missing entries (Python).

    Parameters: quantile=.99, corrlim=.5, include_self=False. The last is a
    documented adaptation: predictions omit the target cell. Positive
    robust scale required for every column; constant/degenerate columns
    are rejected. Fit stores flags, predictions, residuals and row scores.
    This is not a covariance estimator and is not R cellWise parity-tested.
    """
    def __init__(self,quantile=.99,corrlim=.5,include_self=False):
        self.quantile=quantile;self.corrlim=corrlim;self.include_self=include_self

    @staticmethod
    def _array(X):
        X=np.asarray(X,float)
        if X.ndim!=2 or len(X)<1 or X.shape[1]<1 or np.isinf(X).any():
            raise ValueError('DDC requires a two-dimensional array with finite values or NaN')
        return X

    def fit(self,X,y=None):
        X=self._array(X);n,p=X.shape
        if n<4 or not .5<self.quantile<1 or not 0<self.corrlim<=1:
            raise ValueError('invalid DDC sample size or quantile/correlation limit')
        self.location_=np.array([_loc(x) for x in X.T]);self.scale_=np.array([_scale(x-m) for x,m in zip(X.T,self.location_)])
        if np.any(self.scale_<=0):raise ValueError('DDC requires nondegenerate column scales')
        self.cutoff_=float(np.sqrt(chi2.ppf(self.quantile,1)));Z=(X-self.location_)/self.scale_
        U=np.where(np.abs(Z)<=self.cutoff_,Z,np.nan)
        R=np.eye(p);B=np.zeros((p,p));W=np.zeros((p,p))
        for j in range(p):
            for k in range(j):
                R[j,k]=R[k,j]=_corr(U[:,j],U[:,k],self.quantile)
                if abs(R[j,k])>=self.corrlim:
                    W[j,k]=W[k,j]=abs(R[j,k]);B[j,k]=_slope(U[:,j],U[:,k],self.cutoff_);B[k,j]=_slope(U[:,k],U[:,j],self.cutoff_)
        if self.include_self:
            connected=W.sum(1)>0; W[connected,connected]=1.; B[connected,connected]=1.
        self.correlations_=R;self.slopes_=B;self.weights_=W
        P=_predict(U,B,W)
        self.deshrinkage_=np.array([_slope(Z[:,j],P[:,j],self.cutoff_) if W[j].sum()>0 else 1. for j in range(p)])
        E=Z-P*self.deshrinkage_;self.residual_scale_=np.array([_scale(e) for e in E.T]);
        if np.any(self.residual_scale_<=0):raise ValueError('DDC requires positive residual scales')
        self.n_features_in_=p;self.n_samples_in_=n
        d=self.diagnostics(X)
        for k,v in d.items():setattr(self,k+'_',v)
        self.n_iter_=1;self.converged_=True
        return self

    def diagnostics(self,X):
        X=self._array(X)
        if X.shape[1]!=self.n_features_in_:raise ValueError('feature mismatch')
        Z=(X-self.location_)/self.scale_;missing=~np.isfinite(X)
        U=np.where(np.abs(Z)<=self.cutoff_,Z,np.nan)
        P=_predict(U,self.slopes_,self.weights_)*self.deshrinkage_
        residual=(Z-P)/self.residual_scale_;flags=(np.abs(residual)>self.cutoff_)&~missing
        pred=P*self.scale_+self.location_;imp=np.where(flags|missing,pred,X)
        finite=np.isfinite(residual);row=np.divide(np.nansum(chi2.cdf(residual**2,1),axis=1),finite.sum(1),out=np.full(len(X),np.nan),where=finite.sum(1)>0)
        r0=_loc(row) if np.isfinite(row).any() else 0.; rs=_scale(row-r0) if np.isfinite(row).any() else 0.
        return dict(predicted_values=pred,standardized_residuals=residual,cell_outlier_mask=flags,missing_mask=missing,imputed_data=imp,row_scores=row,row_outlier_mask=(row>r0+self.cutoff_*rs) if rs>0 else np.zeros(len(X),bool))

    def transform(self,X):return self.diagnostics(X)['imputed_data']
    def fit_transform(self,X,y=None):return self.fit(X,y).imputed_data_
