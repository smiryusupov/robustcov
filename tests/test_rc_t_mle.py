import numpy as np,pytest
from scipy.stats import multivariate_t
from robustcov.t_mle import StudentTMaximumLikelihood

@pytest.mark.parametrize('df',[1.,3.,None])
def test_likelihood_and_estimands(df):
    X=np.random.default_rng(17).standard_t(4,size=(150,3))
    f=StudentTMaximumLikelihood(df=df,tol=1e-6).fit(X)
    assert np.min(np.diff(f.log_likelihood_history_))>=-1e-8
    np.testing.assert_allclose(f.log_likelihood_,multivariate_t.logpdf(X,loc=f.location_,shape=f.scatter_,df=f.df_).sum(),rtol=1e-11)
    assert np.isclose(f.shape_.trace(),3)
    assert f.covariance_ is None if f.df_<=2 else np.allclose(f.covariance_,f.df_/(f.df_-2)*f.scatter_)
    if df is None:assert .25<=f.df_<=200
    else:assert f.df_==df

def test_exact_first_em_step():
    X=np.random.default_rng(81).normal(size=(40,3));nu=3.;mu=X.mean(0);Z=X-mu;S=Z.T@Z/len(X);d=(Z@np.linalg.inv(S)*Z).sum(1);w=(nu+3)/(nu+d);target=w@X/w.sum();Z=X-target;expected=(Z.T*w)@Z/len(X)
    with pytest.warns(RuntimeWarning):f=StudentTMaximumLikelihood(df=nu,max_iter=1).fit(X)
    np.testing.assert_allclose(f.location_,target,atol=1e-12);np.testing.assert_allclose(f.scatter_,expected,atol=1e-12)

def test_singular_rejected():
    with pytest.raises(np.linalg.LinAlgError):StudentTMaximumLikelihood().fit(np.ones((10,2)))
