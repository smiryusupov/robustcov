import sys,json,numpy as np
import robustcov._robustcov_cpp as cpp
from scipy.stats import chi2
out={}
for n,p in [(80,4),(257,8),(2047,16),(2048,16),(2049,16),(2053,17),(2053,15)]:
 X=np.random.default_rng(42).normal(size=(n,p))
 result=cpp.fit_fast_mcd(X,n_init=4,extra_full_starts=3,n_best=2,max_iter=50,initial_c_steps=2,random_state=7,exact=True,ceil_h=True,raw_consistency_factor=1.,reweight_consistency_factor=1.,reweight_cutoff=chi2.ppf(.975,p))
 for key,value in result.items():out[f'{n}x{p}:{key}']=np.asarray(value)
np.savez(sys.argv[1],**out)
print(json.dumps({'native':cpp.__file__,'workloads':7,'result_fields':len(out),'output':sys.argv[1]}))
