"""Independent construction checks: paper's GK and orthogonal reconstruction."""
import numpy as np
import pytest
from scipy.stats import norm,chi2
from scipy.integrate import quad
from robustcov import OGK
from robustcov.ogk import _tau
from sklearn.base import clone

def scalar_tau(x):
    m=np.median(x);d=np.median(abs(x-m));w=np.array([(1-(v/(4.5*d))**2)**2 if abs(v)<=4.5*d else 0 for v in x-m]);mu=np.average(x,weights=w)
    b=3*norm.ppf(.75);c=quad(lambda u:min(u*u,b*b)*norm.pdf(u),-np.inf,np.inf,epsabs=1e-9)[0]
    return mu,np.sqrt(np.mean(np.minimum((x-mu)**2,9*d*d))/c)

def test_paper_one_pass():
    X=np.random.default_rng(123).normal(size=(80,3));X[:,1]+=.8*X[:,0];X[0]+=20
    scales=np.array([scalar_tau(x)[1] for x in X.T]);Y=X/scales;G=np.eye(3)
    for i in range(3):
        for j in range(i):G[i,j]=G[j,i]=(scalar_tau(Y[:,i]+Y[:,j])[1]**2-scalar_tau(Y[:,i]-Y[:,j])[1]**2)/4
    _,E=np.linalg.eigh(G);A=np.diag(scales)@E;Z=Y@E;ms=np.array([scalar_tau(z) for z in Z.T]);f=OGK(n_iter=1,reweight=False).fit(X)
    np.testing.assert_allclose(f.location_,A@ms[:,0],rtol=1e-7,atol=1e-7);np.testing.assert_allclose(f.covariance_,A@np.diag(ms[:,1]**2)@A.T,rtol=1e-7,atol=1e-7)

def test_reweight_and_transform():
    X=np.random.default_rng(24).normal(size=(100,4));X[:10]+=10
    f=clone(OGK()).fit(X);raw=OGK(reweight=False).fit(X)
    H=raw.raw_distances_<=chi2.ppf(.9,4)*np.median(raw.raw_distances_)/chi2.ppf(.5,4)
    assert np.array_equal(H,f.support_);z=X[H]-X[H].mean(0)
    np.testing.assert_allclose(f.covariance_,(z.T@z/len(z))*.9/chi2.cdf(chi2.ppf(.9,4),6))
    assert np.linalg.eigvalsh(f.covariance_).min()>0 and np.isclose(np.trace(f.shape_),4)
    a=np.array([.5,2.,3.,1.]);b=np.arange(4.);g=OGK().fit(X*a+b)
    np.testing.assert_allclose(g.location_,a*f.location_+b,atol=1e-8);np.testing.assert_allclose(g.covariance_,a[:,None]*f.covariance_*a,atol=1e-8)
    assert np.array_equal(f.support_,g.support_)

def test_degenerate_rejected():
    with pytest.raises(ValueError):OGK().fit(np.ones((20,3)))

def test_provisional_api_and_provenance():
    import robustcov as rc
    import json
    from importlib.resources import files
    manifest=json.loads(files('robustcov').joinpath('_public_api.json').read_text())
    assert 'OGK' in manifest['provisional_top_level'] and 'OGK' in rc.__all__
    assert rc.get_method_provenance('OGK').status=='literature_adaptation'
