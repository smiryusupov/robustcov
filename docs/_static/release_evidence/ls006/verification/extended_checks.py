import json, sys, importlib.util
import numpy as np
import mpmath as mp
import robustcov
from robustcov import geometry as g
mp.mp.dps=90
summary={'package':robustcov.__file__,'geometry':g.__file__,'grid_cases':0,'grid_max_relative_error':0.,'nondiagonal_cases':0,'nondiagonal_max_relative_error':0.,'reversal_max_relative_error':0.}
for a in [-308,-200,-100,0,100,200,308]:
 for b in [-308,-200,-100,0,100,200,308]:
  for t in [-3.,-1.,0.,.25,.5,1.,2.,4.]:
   exponent=(1-t)*a+t*b
   if not -300<=exponent<=300:continue
   r=g.spd_geodesic(10.**a*np.eye(2),10.**b*np.eye(2),t)/(10.**exponent)
   error=float(np.max(np.abs(r-np.eye(2))))
   np.testing.assert_allclose(r,np.eye(2),rtol=2e-12,atol=0.)
   summary['grid_cases']+=1;summary['grid_max_relative_error']=max(summary['grid_max_relative_error'],error)

def oracle(A,B,t):
 # High precision Cholesky factor, whitening and symmetric eigensolve.
 A=mp.matrix(A.tolist());B=mp.matrix(B.tolist());L=mp.cholesky(A);Li=L**-1
 vals,U=mp.eigsy(Li*B*Li.T); V=L*U
 R=V*mp.diag([mp.exp(mp.mpf(t)*mp.log(x)) for x in vals])*V.T
 return np.array(R.tolist(),dtype=float)
rng=np.random.default_rng(20261204)
for p in [2,3,5]:
 for trial in range(3):
  X=rng.normal(size=(p,p));Y=rng.normal(size=(p,p));A0=X@X.T+2*np.eye(p);B0=Y@Y.T+2*np.eye(p)
  for a,b,t in [(0,0,-2.),(0,0,.25),(0,0,.5),(0,0,2.),(200,100,4.),(-200,-100,4.),(200,100,-1.),(-200,-100,-1.),(-308,307,.5),(307,-308,.5),(100,-100,.25),(-100,100,.75)]:
   e=(1-t)*a+t*b; expected=oracle(A0,B0,t)
   actual=g.spd_geodesic(10.**a*A0,10.**b*B0,t)/(10.**e)
   reverse=g.spd_geodesic(10.**b*B0,10.**a*A0,1-t)/(10.**e)
   err=np.linalg.norm(actual-expected,'fro')/np.linalg.norm(expected,'fro')
   rev=np.linalg.norm(reverse-expected,'fro')/np.linalg.norm(expected,'fro')
   assert err<2e-11,(p,trial,a,b,t,err)
   assert rev<2e-11,(p,trial,a,b,t,rev)
   np.linalg.cholesky(actual);np.linalg.cholesky(reverse)
   summary['nondiagonal_cases']+=1
   summary['nondiagonal_max_relative_error']=max(summary['nondiagonal_max_relative_error'],float(err))
   summary['reversal_max_relative_error']=max(summary['reversal_max_relative_error'],float(rev))
summary['unrepresentable_rejections']=0
for a,b,t in [(200,100,6.),(-200,-100,6.),(200,100,-3.),(-200,-100,-3.),(-308,308,2.),(-308,308,-1.)]:
 for A0,B0 in [(np.eye(2),np.eye(2)),(np.array([[2.,.4],[.4,1.]]),np.array([[1.,-.2],[-.2,1.5]]))]:
  try:g.spd_geodesic(10.**a*A0,10.**b*B0,t)
  except ValueError as exc:
   assert 'representable' in str(exc);summary['unrepresentable_rejections']+=1
  else:raise AssertionError((a,b,t))
summary['constant_and_endpoint_checks']=0
for A in [2*np.eye(2),np.array([[2.,.4],[.4,1.]])]:
 for t in [1e308,-1e308,0.,1.]:
  np.testing.assert_array_equal(g.spd_geodesic(A,A,t),A);summary['constant_and_endpoint_checks']+=1
 B=np.array([[1.,-.2],[-.2,1.5]])
 np.testing.assert_array_equal(g.spd_geodesic(A,B,0),A);np.testing.assert_array_equal(g.spd_geodesic(A,B,1),B)
 summary['constant_and_endpoint_checks']+=2
# Directly rerun both installed-package regressions from prior review.
for a,b,t,e in [(1e200,1e100,4.,1e-200),(1e-200,1e-100,4.,1e200)]:
 np.testing.assert_allclose(g.spd_geodesic(a*np.eye(2),b*np.eye(2),t)/e,np.eye(2),rtol=2e-12,atol=0.)
print(json.dumps(summary,indent=2))
