import numpy as np
import robustcov as rc
from robustcov import _native
from robustcov.covariance import _spatial_median

def test_spatial_median_coincidence():
    X=np.array([[0.,0.],[0,0],[1,0],[0,1]])
    c,converged,_=_spatial_median(X)
    assert converged and np.array_equal(c,[0,0])

def test_default_spatial_median_and_legacy_mean(monkeypatch):
    X=np.random.default_rng(42).normal(size=(80,4));X[0]+=30
    mod=_native.require_native();orig=mod.fit_tyler;calls=[]
    def traced(*a,**kw):calls.append(kw);return orig(*a,**kw)
    monkeypatch.setattr(mod,'fit_tyler',traced)
    a=rc.TylerShape(center_method='mean').fit(X);b=rc.TylerShape().fit(X)
    c=rc.TylerShape(center_method='spatial_median').fit(X)
    np.testing.assert_array_equal(b.shape_,c.shape_)
    np.testing.assert_array_equal(b.location_,c.location_)
    np.testing.assert_allclose(a.location_,X.mean(0))
    assert calls[-1]['assume_centered'] and len(calls)==3 and c.center_converged_
    assert np.linalg.norm(c.location_)<np.linalg.norm(a.location_)
    np.testing.assert_allclose(c.shape_,rc.TylerShape(assume_centered=True).fit(X-c.location_).shape_,atol=1e-10)
    np.testing.assert_allclose(c.shape_,rc.TylerShape(center_method='spatial_median').fit(X+10).shape_,atol=1e-6)
    assert rc.RegularizedTyler(center_method='spatial_median').fit(X).center_converged_


def test_spatial_median_concentrated_sample_semantics():
    # A coincident observation has no angular direction. The native solver
    # skips zero-radius observations, unlike the mean-centred fixture.
    X=np.vstack([np.random.default_rng(34).normal(size=(20,4)),np.zeros((60,4))])
    a=rc.TylerShape().fit(X)
    assert np.array_equal(a.location_,np.zeros(4))
    assert np.isfinite(a.shape_).all()
    np.testing.assert_array_equal(a.shape_,rc.TylerShape(center_method="spatial_median").fit(X).shape_)
