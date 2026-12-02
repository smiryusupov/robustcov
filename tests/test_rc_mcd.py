import numpy as np
import robustcov as rc
from scipy.stats import chi2
from sklearn.covariance import MinCovDet
from sklearn.base import clone
import pytest
from robustcov import _native
from robustcov._mcd_finite_sample import pison_factors

def objective(X,H):
    z=X[H]-X[H].mean(0);return np.linalg.slogdet(z.T@z/len(z))[1]

def test_native_and_clone(monkeypatch):
    original=_native.require_native().fit_fast_mcd;calls=[]
    def wrapper(*args,**kw):calls.append(kw);return original(*args,**kw)
    monkeypatch.setattr(_native.require_native(),'fit_fast_mcd',wrapper)
    X=np.random.default_rng(42).normal(size=(80,4));f=clone(rc.FastMCD(n_init=10,n_best=4)).fit(X)
    assert len(calls)==1 and calls[0]['exact'] and not calls[0]['full_starts'] and calls[0]['ceil_h']
    assert calls[0]['n_init']==500 and calls[0]['extra_full_starts']==250
    assert f.effective_elemental_starts_==500 and f.effective_full_starts_==250 and f.effective_n_best_==4
    g=clone(rc.FastMCD(search='full_h_only',n_init=10,n_best=4)).fit(X)
    assert calls[-1]['full_starts'] and calls[-1]['extra_full_starts']==0
    assert g.effective_elemental_starts_==0 and g.effective_full_starts_==10 and g.reweight_calibration_=='asymptotic'
    h=rc.FastMCD(search='legacy').fit(X)
    assert not calls[-1]['exact'] and not calls[-1]['full_starts'] and calls[-1]['extra_full_starts']==0
    assert h.effective_elemental_starts_==100 and h.effective_full_starts_==0 and h.reweight_calibration_=='asymptotic'
    X50=np.random.default_rng(43).normal(size=(500,50));g=clone(rc.FastMCD()).fit(X50)
    assert (g.effective_elemental_starts_,g.effective_full_starts_,g.effective_n_best_,g.effective_initial_c_steps_)==(100,60,10,1)
    assert g.reweight_calibration_=='pison'

def test_pison_correction_and_native_mask():
    X=np.random.default_rng(123).normal(size=(50,5));h=28
    assert np.allclose(pison_factors(50,5,h),(1.230166094146566,1.0743767581981585))
    f=rc.FastMCD(reweight_calibration='pison').fit(X);g=rc.FastMCD(reweight_calibration='asymptotic').fit(X)
    np.testing.assert_array_equal(f.raw_support_,g.raw_support_)
    z=X[f.raw_support_]-f.raw_location_;raw=z.T@z/h*(h/50)/chi2.cdf(chi2.ppf(h/50,5),7)*f.finite_sample_factors_[0]
    np.testing.assert_allclose(f.raw_covariance_,raw,rtol=1e-8,atol=1e-9)
    q=X-f.raw_location_;d=np.einsum('ij,jk,ik->i',q,np.linalg.inv(raw),q)
    np.testing.assert_array_equal(f.support_,d<=chi2.ppf(.975,5))
    z=X[f.support_]-f.location_;C=z.T@z/len(z)*.975/chi2.cdf(chi2.ppf(.975,5),7)*f.finite_sample_factors_[1]
    np.testing.assert_allclose(f.covariance_,C,rtol=1e-7,atol=1e-8)
    np.testing.assert_allclose(f.precision_,np.linalg.inv(f.covariance_),rtol=1e-7,atol=1e-8)
    q=X-f.location_;np.testing.assert_allclose(f.distances_,np.einsum('ij,jk,ik->i',q,f.precision_,q),rtol=1e-7,atol=1e-8)
    with pytest.raises(ValueError):rc.FastMCD(reweight_calibration='pison',reweight_alpha=.9).fit(X)

@pytest.mark.parametrize("n", [0, 1, 3, 4])
@pytest.mark.parametrize("search", ["legacy", "improved", "full_h_only"])
def test_insufficient_rows(n, search):
    with pytest.raises(ValueError, match="insufficient rows"):
        rc.FastMCD(search=search).fit(np.ones((n, 4)))
