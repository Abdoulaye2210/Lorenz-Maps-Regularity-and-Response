"""Lorenz-type maps f(s) = -1 + G(s^alpha) on (0,1], odd extension; G(u) = u S(2u-1),
roof r(s) = -c log s + R(2s^alpha-1), observable Z(2 s^alpha -1).  Non-rigorous numerics."""
import numpy as np
from numpy.polynomial import chebyshev as C
class Model:
    def __init__(self, cf, alpha, cr=None, c_log=None, cz=None):
        self.cf=np.array(cf,float); self.al=float(alpha)
        self.cfd=C.chebder(self.cf); self.cfdd=C.chebder(self.cfd); self.cfddd=C.chebder(self.cfdd)
        self.cr=None if cr is None else np.array(cr,float); self.cz=None if cz is None else np.array(cz,float)
        self.c_log=c_log
    # G and derivatives in u
    def G(self,u):  return u*C.chebval(2*u-1,self.cf)
    def G1(self,u): return C.chebval(2*u-1,self.cf)+2*u*C.chebval(2*u-1,self.cfd)
    def G2(self,u): return 4*C.chebval(2*u-1,self.cfd)+4*u*C.chebval(2*u-1,self.cfdd)
    def G3(self,u): return 12*C.chebval(2*u-1,self.cfdd)+8*u*C.chebval(2*u-1,self.cfddd)
    def fpos(self,s): return -1+self.G(s**self.al)
    def dfpos(self,s): u=s**self.al; return self.al*u*self.G1(u)/s
    def gpos(self,s):
        s=np.asarray(s,float); out=np.zeros_like(s); m=s>0; u=s[m]**self.al
        out[m]=s[m]/(self.al*u*self.G1(u)); return out
    def inv_pos(self,y):
        """s in (0,1] with f(s)=y, for y in (-1, f(1)]"""
        y=np.asarray(y,float); t=1+y
        ug=np.linspace(0,1,20001); Gg=self.G(ug)
        u=np.interp(t,Gg,ug)
        for _ in range(60):
            du=(self.G(u)-t)/self.G1(u); u=np.clip(u-du,0,1)
            if np.max(np.abs(du))<1e-17: break
        return u**(1/self.al)
    def r(self,s): u=s**self.al; return -self.c_log*np.log(s)+C.chebval(2*u-1,self.cr)
    def Z(self,s): u=s**self.al; return C.chebval(2*u-1,self.cz)
    def logdf(self,s): u=s**self.al; return np.log(self.al)+np.log(self.G1(u))+(self.al-1)*np.log(s)

class Colloc:
    """collocation operator w -> I_delta L w on N+1 nodes of [-1,1] (piecewise linear densities)"""
    def __init__(self, M, N):
        self.M=M; self.N=N; self.d=2.0/N; y=np.linspace(-1,1,N+1); self.y=y
        f1=M.fpos(1.0); vr=(y>-1)&(y<f1)
        pr=np.where(vr, M.inv_pos(np.clip(y,-1+1e-300,f1)), np.where(y<=-1,0.0,1.0))
        gr=M.gpos(pr)*vr
        self.pr=pr; self.vr=vr; self.gr=gr; self.pl=-pr[::-1]; self.gl=gr[::-1]
        self.kr,self.tr=self._lin(pr); self.kl,self.tl=self._lin(self.pl)
    def _lin(self,p):
        t=(p+1)/self.d; k=np.minimum(np.floor(t).astype(np.int64),self.N-1); return k,t-k
    def interp(self,w,k,t): return (1-t)*w[k]+t*w[k+1]
    def K(self,w): return self.gr*self.interp(w,self.kr,self.tr)+self.gl*self.interp(w,self.kl,self.tl)
    def Kplus(self,w): return self.gr*self.interp(w,self.kr,self.tr)
    def mass(self,w): return self.d*(w.sum()-0.5*(w[0]+w[-1]))
    def density(self,tol=1e-15,maxit=2000):
        w=np.ones(self.N+1); w[0]=w[-1]=0
        for it in range(maxit):
            wn=self.K(w); wn/=self.mass(wn); e=np.abs(wn-w).max(); w=wn
            if e<tol: break
        return 0.5*(w+w[::-1])
    def resolvent(self,q,h0,tol=1e-15,maxit=4000):
        """sum_n K^n q with the h0-component removed at each step (q of zero mean)"""
        out=np.zeros_like(q); v=q-self.mass(q)*h0
        for n in range(maxit):
            out+=v; v=self.K(v); v-=self.mass(v)*h0
            if self.d*np.abs(v).sum()<tol: break
        return out
    def integrate(self,phi,w,ngeo=70):
        """2*int_0^1 phi(s) w(s) ds for even w (piecewise linear on the nodes), graded near 0"""
        gx,gw=np.polynomial.legendre.leggauss(10); h=self.N//2; d=self.d
        e=d*2.0**(-np.arange(ngeo,-1,-1.0)); a=e[:-1]; b=e[1:]
        X=(0.5*(b-a))[:,None]*gx[None,:]+(0.5*(a+b))[:,None]; Wq=(0.5*(b-a))[:,None]*gw[None,:]
        tot=np.sum(phi(X)*(w[h]+(w[h+1]-w[h])*X/d)*Wq)
        a=self.y[h+1:-1]; b=self.y[h+2:]
        X=(0.5*d)*gx[None,:]+(0.5*(a+b))[:,None]; Wq=(0.5*d)*gw[None,:]
        wl=w[h+1:-1][:,None]; wr=w[h+2:][:,None]
        tot+=np.sum(phi(X)*(wl+(wr-wl)*(X-a[:,None])/d)*Wq)
        return 2*tot
    def Ldot_h(self,h0,vfun):
        """-(L(v h0))' at the nodes, v given on (0,1] (odd extension of the velocity)"""
        vr=np.where(self.vr,vfun(np.maximum(self.pr,1e-300)),0.0)
        F=vr*self.Kplus(h0); F=F-F[::-1]           # right branch + left branch (v odd, h0 even)
        q=np.zeros_like(F); q[1:-1]=-(F[2:]-F[:-2])/(2*self.d); return q
