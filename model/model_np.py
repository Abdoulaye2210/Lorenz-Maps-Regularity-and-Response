import numpy as np, json
from numpy.polynomial import chebyshev as C
import os
m=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'model.json')))
LU=(-11+np.sqrt(1201.0))/2; AL=(8/3)/LU
CF=np.array([float(x) for x in m['f_cheb']]); CR=np.array([float(x) for x in m['r_cheb']]); CZ=np.array([float(x) for x in m['Z_cheb']])
CFd=C.chebder(CF); CFdd=C.chebder(CFd)
def fpos(s):
    u=s**AL; return -1+u*C.chebval(2*u-1,CF)
def G1(u):   # d/du [u S(u)]
    return C.chebval(2*u-1,CF)+u*2*C.chebval(2*u-1,CFd)
def G2(u):   # d2/du2 [u S(u)] = 2 S' + u S''
    return 2*2*C.chebval(2*u-1,CFd)+u*4*C.chebval(2*u-1,CFdd)
def dfpos(s):
    u=s**AL; return G1(u)*AL*u/s
def d2fpos(s):
    u=s**AL; return (AL*u/s**2)*(AL*u*G2(u)+(AL-1)*G1(u))
def rpos(s):
    u=s**AL; return -np.log(s)/LU+C.chebval(2*u-1,CR)
def Zpos(s):
    u=s**AL; return C.chebval(2*u-1,CZ)
def f(x):
    x=np.asarray(x,float); return np.where(x>0,fpos(np.abs(x)),-fpos(np.abs(x)))
def inv_pos(y, it=60):
    """preimage under the right branch: s in (0,1] with fpos(s)=y, y in (-1, f(1)]"""
    y=np.asarray(y,float)
    # initial guess via monotone interpolation on a fine grid in u
    ug=np.linspace(0,1,200001)[1:]; sg=ug**(1/AL); fg=fpos(sg)
    s=np.interp(y,fg,sg)
    for k in range(it):
        s=np.clip(s,1e-300,1.0)
        s_new=s-(fpos(s)-y)/dfpos(s)
        s_new=np.where(s_new<=0, s/2, s_new); s_new=np.minimum(s_new,1.0)
        if np.max(np.abs(s_new-s)/np.maximum(s,1e-300))<1e-15: s=s_new; break
        s=s_new
    return s
