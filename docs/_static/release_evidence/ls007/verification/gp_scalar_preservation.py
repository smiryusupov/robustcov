import subprocess,importlib.util,numpy as np,torch,json
from pathlib import Path
from robustcov import gpytorch_kernels as new
p=Path('/tmp/robustcov-ls007-baseline-gp.py');p.write_bytes(subprocess.check_output(['git','-C','/tmp/robustcov-ls007','show','615b818:robustcov/gpytorch_kernels.py']))
s=importlib.util.spec_from_file_location('oldgp',p);old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
count=0
for dtype in [torch.float32,torch.float64]:
 for name,extra in [('RobustMahalanobisRBFKernel',{}),*[('RobustMahalanobisMaternKernel',{'nu':n}) for n in [.5,1.5,2.5,np.inf]]]:
  a=getattr(old,name)(np.array([[2.,.3],[.3,.8]]),**extra).to(dtype=dtype);b=getattr(new,name)(np.array([[2.,.3],[.3,.8]]),**extra).to(dtype=dtype);a.lengthscale=.7;b.load_state_dict(a.state_dict());torch.manual_seed(907);X=torch.randn(5,2,dtype=dtype);Y=torch.randn(3,2,dtype=dtype)
  for args,kwargs in [((X,Y),{}),((X,X),{}),((X,X),{'diag':True})]:
   assert torch.equal(a(*args,**kwargs).to_dense(),b(*args,**kwargs).to_dense());count+=1
print(json.dumps({'exact_valid_scalar_GP_comparisons':count},indent=2))
