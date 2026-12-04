import subprocess,sys,os,json,zipfile,shutil,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
reference=Path('/tmp/robustcov-ls006-reference')
old=next(Path('/tmp/robustcov-ls005-venv/lib/python3.14/site-packages/robustcov').glob('_robustcov_cpp*.so'))
shutil.copy2(old,reference/'robustcov'/old.name)
ref_off=Path('/tmp/robustcov-ls006-runtime-reference-off');ref_off.mkdir(exist_ok=True)
with zipfile.ZipFile(next(Path('/tmp/robustcov-ls006-wheels/reference-off').glob('*.whl'))) as z:z.extractall(ref_off)
roots={'on':'/tmp/robustcov-ls006-runtime-on','off':'/tmp/robustcov-ls006-runtime-off','threading-only':'/tmp/robustcov-ls006-runtime-threading-only','reference-on':str(reference),'reference-off':str(ref_off)}
data={};caps={}
for role,root in roots.items():
 for threads in ([1] if role in ['off','reference-off'] else [1,2]):
  key=f'{role}-{threads}';target=here/f'fastmcd-{key}.npz'
  env=dict(os.environ,PYTHONPATH=root,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS=str(threads),MPLCONFIGDIR='/tmp/robustcov-ls006-mpl')
  probe='import json, robustcov._robustcov_cpp as c; print(json.dumps({"native":c.__file__,"openmp":c.has_openmp(),"threads":c.get_num_threads(),"api":c.__robustcov_native_api__}))'
  c=json.loads(subprocess.check_output([sys.executable,'-c',probe],env=env,text=True));assert c['openmp']==(role not in ['off','reference-off']);assert c['api']==2
  c['sha256']=hashlib.sha256(Path(c['native']).read_bytes()).hexdigest();caps[key]=c
  subprocess.run([sys.executable,str(here/'fastmcd_worker.py'),str(target)],env=env,text=True,capture_output=True,check=True)
  data[key]=dict(np.load(target))
exact={}
for a,b in [('on-1','reference-on-1'),('on-2','reference-on-2'),('off-1','reference-off-1')]:
 assert caps[a]['sha256']==caps[b]['sha256']
 for field,v in data[a].items():np.testing.assert_array_equal(v,data[b][field],err_msg=f'{a} {b} {field}')
 exact[a+' vs '+b]={'fields':len(data[a]),'native_binary_identical':True,'all_fields_exact':True}
ordinary={}
for threads in [1,2]:
 A,B=data[f'threading-only-{threads}'],data[f'on-{threads}'];maxabs=0.;maxscaled=0.;nonexact=[]
 for field,a in A.items():
  b=B[field]
  if not np.array_equal(a,b):
   nonexact.append(field);assert np.issubdtype(a.dtype,np.number)
   maxabs=max(maxabs,float(np.max(np.abs(a-b))));maxscaled=max(maxscaled,float(np.max(np.abs(a-b)/np.maximum(1.,np.abs(b)))))
  if field.endswith(':support') or field.endswith(':raw_support'):np.testing.assert_array_equal(a,b)
  elif np.issubdtype(a.dtype,np.number):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-11,err_msg=field)
  else:np.testing.assert_array_equal(a,b)
 ordinary[str(threads)]={'fields':len(A),'exact_supports':True,'within_tolerance':True,'nonexact_fields':nonexact,'max_absolute_difference':maxabs,'max_abs_difference_over_max_1_abs_reference':maxscaled}
header='/tmp/robustcov-ls006/src/openmp_compat.h';policies={}
for role,flags in [('on',['-fopenmp']),('off',[]),('threading-only',['-fopenmp','-DROBUSTCOV_DISABLE_OPENMP_SIMD=1'])]:
 result=subprocess.run(['c++',*flags,'-dM','-E','-x','c++','-include',header,'-'],input='',text=True,capture_output=True,check=True).stdout
 selected=[s for s in result.splitlines() if s.startswith('#define _OPENMP ') or s.startswith('#define ROBUSTCOV_HAS_OPENMP_SIMD ')]
 policies[role]=selected
print(json.dumps({'capabilities':caps,'preprocessor_capabilities':policies,'workloads':7,'exact_same_configuration_LS005_comparisons':exact,'threading_without_SIMD_vs_supported_SIMD':ordinary,'windows_status':'PENDING genuine MSVC 19.52 CI; clang-cl on Linux is not an MSVC environment'},indent=2))
