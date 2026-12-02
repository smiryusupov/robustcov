"""Pison--Van Aelst--Willems finite-sample correction, analytical fit branch.

Pison et al., Metrika 55 (2002), 111--123, Sections 3--4. Numerical fit
coefficients from the published robustbase covMcd.R analytic-fit tables
(.MCDcnp2 and .MCDcnp2.rew; https://rdrr.io/cran/robustbase/src/R/covMcd.R).
The mathematical fit is implemented directly; no R code or simulated lookup
tables are used. Extrapolation beyond the original fitted domain is explicit.
Nominal alpha is relative to the minimum h, not h/n.
"""
import numpy as np

# magnitudes and exponents at q=2 and q=3 for nominal alpha=.5,.875
_FIT = {
    False: (((1.42764571687802,1.26263336932151),(1.06141115981725,1.28907991440387)),
            ((.455179464070565,1.11192541278794),(.294241208320834,1.09649329149811))),
    True: (((1.02842572724793,1.67659883081926),(.26800273450853,1.35968562893582)),
           ((.544482443573914,1.25994483222292),(.343791072183285,1.25159004257133))),
}
_LOW_DIM = {
    (False,1): ((.262024211897096,.604756680630497),(-.351584646688712,1.01646567502486)),
    (False,2): ((.673292623522027,.691365864961895),(.446537815635445,1.06690782995919)),
    (True,1): ((1.11098143415027,1.5182890270453),(-.66046776772861,.88939595831888)),
    (True,2): ((3.11101712909049,1.91401056721863),(.79473550581058,1.10081930350091)),
}

def pison_factors(n,p,h):
    """Return raw and reweighted factors for an ML-denominator covariance.

    This is the analytical-fit approximation, not exact unbiasedness or
    robustbase parity. No small-sample simulation-table overrides.
    """
    hmin=(n+p+1)//2
    if not (n>p>=1 and max(hmin,p+1)<=h<=n):raise ValueError('Pison factors require minimum MCD h or larger')
    if h==n:return 1.,1.
    alpha=.5+.5*(h-hmin)/(n-hmin)
    factors=[]
    for reweighted in (False,True):
        if p<=2:
            y=[1-a/n**b for a,b in _LOW_DIM[reweighted,p]]
        else:
            y=[]
            for (a,b),(c,d) in _FIT[reweighted]:
                # log deficit is affine in log(q p^2) at the two fit anchors.
                u=np.log(a)-b*np.log(p);v=np.log(c)-d*np.log(p)
                exponent=(u-v)/np.log(1.5)
                intercept=u+exponent*np.log(2*p*p)
                y.append(1-np.exp(intercept-exponent*np.log(n)))
        denom=float(np.interp(alpha,[.5,.875,1.],[*y,1.]))
        if not np.isfinite(denom) or denom<=0:raise ValueError('Pison analytical fit outside valid range')
        factors.append(1/denom)
    return tuple(factors)
