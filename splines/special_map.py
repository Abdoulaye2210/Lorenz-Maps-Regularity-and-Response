"""The odd maps f_c(s) = -1 + 0.3 s^0.22 + c s^1.1 on (0,1] of Section 10.4, G_c(u) = a u + c u^5, a = 0.3, alpha = 0.22, with
parameter c.  At c = c* the orbits of 1 and of -1 reach the discontinuity at the second step, f^2_{c*}(1) = 0.
Used by local_structure.py."""
import numpy as np
from numpy.polynomial import polynomial as Pm, chebyshev as C
from scipy.optimize import brentq
from lorenzmap2 import Model

a, al = 0.3, 0.22
beta = 1 / al - 1

def cheb_coeffs(c):
    """G(u) = u S(2u-1) with S = a + c u^4, u = (x+1)/2"""
    p = Pm.polymul(Pm.polypow([0.5, 0.5], 4), [c])
    p = Pm.polyadd(p, [a])
    return C.poly2cheb(p)

def model(c): return Model(cheb_coeffs(c), al)

def f(s, c):
    u = np.abs(s) ** al; g = a * u + c * u ** 5
    return np.where(s > 0, -1 + g, 1 - g)

def fp(s, c):
    u = np.abs(s) ** al; return al * np.abs(s) ** (al - 1) * (a + 5 * c * u ** 4)

def orbit(c, n):
    y = [1.0]
    for _ in range(n): y.append(float(f(y[-1], c)))
    return y

cs = brentq(lambda c: orbit(c, 2)[2], 1.2, 1.4, xtol=1e-16)


def ydot(cn, n):
    """d y_n / dc at c = cn by the complex step"""
    s = 1.0 + 0j; c = cn + 1e-30j
    for _ in range(n):
        u = (s if s.real > 0 else -s) ** al; g = a * u + c * u ** 5
        s = -1 + g if s.real > 0 else 1 - g
    return s.imag / 1e-30
