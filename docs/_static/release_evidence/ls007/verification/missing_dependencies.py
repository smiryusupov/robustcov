import importlib.util,json,numpy as np
import robustcov as rc
for name in ['shap','lime','torch','gpytorch','sklearn']:assert importlib.util.find_spec(name) is None,name
reference=rc.RobustExplanationReference(max_samples=10).fit(np.random.default_rng(907).normal(size=(30,2)))
checks={}
for name,fn,fragment in [
 ('SHAP',lambda:rc.make_shap_explainer(lambda X:X.sum(axis=1),reference),'robustcov[explain]'),
 ('LIME',lambda:rc.make_lime_tabular_explainer(reference),'robustcov[explain]'),
]:
 try:fn()
 except ImportError as e:assert fragment in str(e);checks[name]=str(e)
 else:raise AssertionError(name)
from robustcov.gpytorch_kernels import RobustMahalanobisRBFKernel,RobustMahalanobisMaternKernel
for cls in [RobustMahalanobisRBFKernel,RobustMahalanobisMaternKernel]:
 try:cls(np.eye(2))
 except ImportError as e:assert 'torch and gpytorch' in str(e);checks[cls.__name__]=str(e)
 else:raise AssertionError(cls)
from robustcov.sklearn_kernels import RobustMahalanobisRBF
try:RobustMahalanobisRBF(np.eye(2))
except ImportError as e:assert 'scikit-learn' in str(e);checks['sklearn']=str(e)
else:raise AssertionError('sklearn')
assert rc.native_available()
checks['core_native_available']=True
print(json.dumps(checks,indent=2))
