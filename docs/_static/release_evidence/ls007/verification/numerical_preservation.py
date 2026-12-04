import json,subprocess,importlib.util,hashlib,os,sys,numpy as np
from pathlib import Path
from robustcov import geometry as new
import robustcov._robustcov_cpp as cpp
r='/tmp/robustcov-ls007';base='615b8188305e2ef2067199f976b51e9e22ed0523'
p=Path('/tmp/robustcov-ls007-baseline-geometry.py');p.write_bytes(subprocess.check_output(['git','-C',r,'show',base+':robustcov/geometry.py']))
spec=importlib.util.spec_from_file_location('old',p);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
rng=np.random.default_rng(42);count=0
for p in [2,3,7]:
 for _ in range(10):
  X=rng.normal(size=(p,p));A=X@X.T+np.eye(p);Y=rng.normal(size=(p,p));B=Y@Y.T+np.eye(p)
  for name,args in [('trace_normalize',(A,)),('det_normalize',(A,)),('spd_power',(A,-.5)),('spd_log',(A,)),('spd_exp',(A/10,)),('spd_geodesic',(A,B,.4)),('affine_invariant_distance',(A,B)),('log_euclidean_distance',(A,B))]:
   np.testing.assert_array_equal(getattr(new,name)(*args),getattr(old,name)(*args));count+=1
assert old.log_euclidean_distance(np.eye(1),np.eye(2))==0
try:new.log_euclidean_distance(np.eye(1),np.eye(2))
except ValueError:pass
else:raise AssertionError('shape regression')
sha=hashlib.sha256(Path(cpp.__file__).read_bytes()).hexdigest();assert sha=='86667484071b07fee4151742e36c9f7ec8faa2ac6c6024b756208bb3cd3e2580'
assert Path(r+'/src/robustcov_cpp.cpp').read_bytes()==subprocess.check_output(['git','-C',r,'show',base+':src/robustcov_cpp.cpp'])
print(json.dumps({'exact_valid_geometry_comparisons':count,'registered_shape_reproduction_now_rejected':True,'native_sha256':sha,'native_identical_to_accepted':True,'Cplusplus_source_byte_identical':True},indent=2))
