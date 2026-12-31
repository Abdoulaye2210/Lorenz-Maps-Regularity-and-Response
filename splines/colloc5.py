"""Collocation with quintic splines (C^4), otherwise identical to Colloc3."""
import numpy as np
from scipy.interpolate import make_interp_spline
from lorenzmap2 import Colloc3
class _CSpl:
    """quintic interpolating spline of complex data (real and imaginary parts separately)"""
    def __init__(self, y, w):
        self.re = make_interp_spline(y, np.real(w), k=5)
        self.im = make_interp_spline(y, np.imag(w), k=5) if np.iscomplexobj(w) else None
    def __call__(self, x, nu=0):
        v = self.re(x, nu)
        return v if self.im is None else v + 1j * self.im(x, nu)
    def integrate(self, a, b):
        v = self.re.integrate(a, b)
        return v if self.im is None else v + 1j * self.im.integrate(a, b)
class Colloc5(Colloc3):
    def spl(self, w): return _CSpl(self.y, w)
    def mass(self, w): return self.spl(w).integrate(-1, 1)
    def Ldot_h(self, h0, vfun):
        S = self.spl(h0)
        vr = np.where(self.gr != 0, vfun(np.maximum(self.xr, 1e-300)), 0.0)
        F = self.gr * vr * S(self.xr); F = F - F[::-1]
        return -_CSpl(self.y, F)(self.y, 1)
