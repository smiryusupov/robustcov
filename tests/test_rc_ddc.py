import numpy as np
from numpy.testing import assert_allclose
from robustcov import DDC
from robustcov.ddc import _scale,_loc,_predict,_slope
import pytest

def test_paper_scalar_and_combination():
    y=np.array([-2.,-1.,1.,2.,30.]);s=np.median(abs(y));assert_allclose(_scale(y),s*np.sqrt(np.minimum((y/s)**2,6.25).mean()/.845))
    x=np.arange(1.,10.);assert_allclose(_slope(2*x,x,2.576),2.)
    U=np.array([[2.,np.nan,4.],[np.nan,np.nan,np.nan]]);B=np.array([[0,1,2.],[1,0,1],[1,1,0]]);W=np.ones((3,3))-np.eye(3)
    assert_allclose(_predict(U,B,W),[[8,3,2],[0,0,0]])

def fixture():
    r=np.random.default_rng(712);a=r.normal(size=300);X=np.column_stack([a+.15*r.normal(size=300),a+.15*r.normal(size=300),-a+.15*r.normal(size=300)])
    X[0,0]+=20;X[1,1]=np.nan;return X

def test_detection_and_imputation():
    X=fixture();f=DDC().fit(X);assert f.cell_outlier_mask_[0,0];assert f.missing_mask_[1,1] and not f.cell_outlier_mask_[1,1];assert np.isfinite(f.imputed_data_).all();keep=~(f.cell_outlier_mask_|f.missing_mask_);assert_allclose(f.imputed_data_[keep],X[keep]);assert np.all(np.diag(f.weights_)==0)

def test_equivariance():
    X=fixture();f=DDC().fit(X);a=np.array([2.,-3.,.5]);b=np.array([7.,3.,1.]);g=DDC().fit(X*a+b);assert np.array_equal(f.cell_outlier_mask_,g.cell_outlier_mask_);assert_allclose(g.imputed_data_,f.imputed_data_*a+b,atol=1e-8)

def test_reject_degenerate():
    with pytest.raises(ValueError):DDC().fit(np.ones((10,2)))

def test_self_combination_option():
    X=fixture();f=DDC(include_self=True).fit(X);connected=(f.weights_-np.diag(np.diag(f.weights_))).sum(1)>0
    assert np.array_equal(np.diag(f.weights_)>0,connected)
    assert np.isfinite(f.imputed_data_).all()

def test_api_manifest_and_provenance():
    import robustcov as rc
    assert 'DDC' in rc.__all__ and 'DDC' in rc.PUBLIC_ESTIMATOR_PROVENANCE_NAMES
    assert rc.METHOD_PROVENANCE['DDC'].status=='literature_adaptation'
