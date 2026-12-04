# Copyright 2026 robustcov contributors
# SPDX-License-Identifier: Apache-2.0
"""Orthogonalized GK scatter, adapted from Maronna & Zamar (2002).

Two orthogonalization passes with tau location/scale, followed by median
radial calibrated hard reweighting. Gaussian scale corrections are explicit.
Python implementation, not a fully affine-equivariant estimator.
"""
import numpy as np
from scipy.stats import norm, chi2
from ._estimator import EstimatorMixin
from ._utils import check_array


def _tau(x):
    x=np.asarray(x,float)
    med=np.median(x,axis=0); mad=np.median(np.abs(x-med),axis=0)
    if np.any(mad<=0): raise ValueError('OGK requires positive marginal MAD')
    u=(x-med)/mad
    w=np.maximum(1-(u/4.5)**2,0)**2
    mu=(w*x).sum(axis=0)/w.sum(axis=0)
    # Normal consistency for the capped squared residual, with raw MAD.
    a=norm.ppf(.75); b=3*a
    normal_expectation=1-2*(b*norm.pdf(b)+norm.sf(b))+2*b*b*norm.sf(b)
    s=mad*np.sqrt(np.mean(np.minimum(((x-mu)/mad)**2,9),axis=0)/normal_expectation)
    if np.any(s<=0) or not np.all(np.isfinite(s)): raise ValueError('degenerate OGK scale')
    return mu,s


class OGK(EstimatorMixin):
    """Orthogonalized GK with tau scale and optional hard reweighting.

    Gaussian calibrated tau scale and truncated-normal covariance correction
    are explicit adaptations. Rejects degenerate marginal scales or singular
    final scatter instead of silently regularizing them.
    """
    def __init__(self,n_iter=2,reweight=True,beta=.9):
        self.n_iter,self.reweight,self.beta=n_iter,reweight,beta

    def fit(self,X,y=None):
        X=check_array(X); n,p=X.shape
        if int(self.n_iter)!=self.n_iter or self.n_iter<1 or n<=p or not 0<self.beta<1:
            raise ValueError('OGK requires n>p, positive integer n_iter and beta in (0,1)')
        Z=X.copy(); A=np.eye(p)
        for _ in range(self.n_iter):
            _,s=_tau(Z); Y=Z/s
            U=np.eye(p)
            for i in range(p):
                for j in range(i):
                    _,plus=_tau(Y[:,i]+Y[:,j]); _,minus=_tau(Y[:,i]-Y[:,j])
                    U[i,j]=U[j,i]=(plus**2-minus**2)/4
            _,E=np.linalg.eigh(U)
            Z=Y@E; A=A@(s[:,None]*E)
        mu,s=_tau(Z); self.raw_location_=A@mu
        self.raw_covariance_=(A*s**2)@A.T
        self.raw_covariance_=(self.raw_covariance_+self.raw_covariance_.T)/2
        self.raw_distances_=self._d2(X,self.raw_location_,self.raw_covariance_)
        self.reweight_threshold_=chi2.ppf(self.beta,p)*np.median(self.raw_distances_)/chi2.ppf(.5,p)
        self.support_=self.raw_distances_<=self.reweight_threshold_ if self.reweight else np.ones(n,bool)
        self.location_=self.raw_location_.copy(); self.covariance_=self.raw_covariance_.copy()
        self.consistency_factor_=1.
        if self.reweight:
            H=X[self.support_]
            if len(H)<=p: raise ValueError('OGK reweighted support too small')
            self.location_=H.mean(0); Q=H-self.location_
            self.consistency_factor_=self.beta/chi2.cdf(chi2.ppf(self.beta,p),p+2)
            self.covariance_=Q.T@Q/len(H)*self.consistency_factor_
        self.distances_=self._d2(X,self.location_,self.covariance_)
        self.precision_=np.linalg.inv(self.covariance_)
        self.shape_=p*self.covariance_/np.trace(self.covariance_)
        self.n_iter_=int(self.n_iter); self.converged_=True
        self.n_samples_in_,self.n_features_in_=n,p
        return self

    @staticmethod
    def _d2(X,mu,C):
        L=np.linalg.cholesky(C); Z=np.linalg.solve(L,(X-mu).T)
        return np.sum(Z*Z,axis=0)

    def mahalanobis(self,X):
        return self._d2(check_array(X),self.location_,self.covariance_)
