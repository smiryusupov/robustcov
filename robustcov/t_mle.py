# Copyright 2026 robustcov contributors
# SPDX-License-Identifier: Apache-2.0
"""Exact multivariate-t likelihood EM/ECME (local optimizer)."""
from __future__ import annotations
import warnings
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from ._estimator import EstimatorMixin
from ._utils import check_array


def _distances(X, mu, scatter):
    L = np.linalg.cholesky(scatter)
    Z = solve_triangular(L, (X - mu).T, lower=True, check_finite=False)
    return np.sum(Z * Z, axis=0), 2 * np.log(np.diag(L)).sum()


def _loglik(d2, logdet, p, nu):
    n = len(d2)
    return float(n * (gammaln((nu+p)/2) - gammaln(nu/2)
                 - p/2*np.log(nu*np.pi) - logdet/2)
                 - (nu+p)/2*np.log1p(d2/nu).sum())


class StudentTMaximumLikelihood(EstimatorMixin):
    """Exact t scale/location likelihood updates, fixed df or bounded ECME.

    ``df=None`` estimates ``df`` in ``df_bounds`` by an observed-likelihood conditional
    maximization after each EM location/scale step. No trace normalization or
    ridge is used during fitting. ``covariance_`` is ``None`` if ``df_ <= 2``.
    This is a local optimizer; full rank does not guarantee existence of a
    bounded likelihood for every sample/df. Nonconvergence is explicit.
    """
    def __init__(self, df=3.0, *, df_bounds=(0.25, 200.0), initial_df=5.0,
                 max_iter=1000, tol=1e-7, assume_centered=False):
        self.df, self.df_bounds, self.initial_df = df, df_bounds, initial_df
        self.max_iter, self.tol, self.assume_centered = max_iter, tol, assume_centered

    def fit(self, X, y=None):
        X = check_array(X)
        n,p = X.shape
        if n <= p or int(self.max_iter) < 1 or not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("requires n > p and positive iteration/tolerance settings")
        lo,hi = map(float,self.df_bounds)
        if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi):
            raise ValueError("invalid positive finite df_bounds")
        nu = float(np.clip(self.initial_df,lo,hi) if self.df is None else self.df)
        if not np.isfinite(nu) or nu <= 0:
            raise ValueError("df must be positive and finite")
        mu = np.zeros(p) if self.assume_centered else X.mean(0)
        Z = X - mu
        scatter = Z.T @ Z/n
        d2,ld = _distances(X,mu,scatter)
        history = [_loglik(d2,ld,p,nu)]
        self.converged_ = False
        for iteration in range(1,int(self.max_iter)+1):
            old_mu,old_scatter,old_nu = mu,scatter,nu
            w = (nu+p)/(nu+d2)
            mu = np.zeros(p) if self.assume_centered else (w @ X)/w.sum()
            Z = X - mu
            scatter = (Z.T * w) @ Z/n
            scatter = (scatter+scatter.T)/2
            d2,ld = _distances(X,mu,scatter)
            if self.df is None:
                # ECME: maximize actual likelihood in log(df); include the old
                # value and both bounds so no accepted df step reduces it.
                objective = lambda a: -_loglik(d2,ld,p,np.exp(a))
                opt = minimize_scalar(objective,bounds=(np.log(lo),np.log(hi)),
                                      method="bounded",options={"xatol":1e-10})
                candidates = [nu,lo,hi]
                if opt.success and np.isfinite(opt.fun):
                    candidates.append(float(np.exp(opt.x)))
                nu = max(candidates,key=lambda v:_loglik(d2,ld,p,v))
            ll = _loglik(d2,ld,p,nu)
            if not np.isfinite(ll) or ll < history[-1] - 1e-9*max(1,abs(history[-1])):
                raise FloatingPointError("nonfinite or decreasing t log likelihood")
            change = max(np.linalg.norm(scatter-old_scatter)/max(np.linalg.norm(old_scatter),np.finfo(float).tiny),
                         np.linalg.norm(mu-old_mu)/max(np.sqrt(np.trace(old_scatter)),np.finfo(float).tiny),
                         abs(nu-old_nu)/old_nu)
            improvement = abs(ll-history[-1])/max(1,abs(history[-1]))
            history.append(ll)
            if change <= self.tol and improvement <= self.tol:
                self.converged_ = True
                break
        self.n_features_in_, self.n_iter_ = p, iteration
        self.location_, self.scatter_, self.df_ = mu,scatter,nu
        self.shape_ = scatter*p/np.trace(scatter)
        self.covariance_ = scatter*nu/(nu-2) if nu>2 else None
        self.scatter_precision_ = np.linalg.inv(scatter)
        self.log_likelihood_history_ = np.asarray(history)
        self.log_likelihood_ = history[-1]
        self.df_at_bound_ = bool(self.df is None and (np.isclose(nu,lo) or np.isclose(nu,hi)))
        if not self.converged_:
            warnings.warn("StudentTMaximumLikelihood did not converge",RuntimeWarning)
        return self
