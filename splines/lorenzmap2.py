"""Lorenz-type maps f(s) = -1 + G(s^alpha) on (0,1], odd extension; G(u) = u S(2u-1),
roof r(s) = -c log s + R(2s^alpha-1), observable Z(2 s^alpha -1).

Extension of lorenzmap.py: complex coefficients and complex exponents are allowed, so that
the derivative of the discretised problem can be computed by the complex step method.
Non-rigorous numerics."""
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.interpolate import CubicSpline


class Model:
    def __init__(self, cf, alpha, cr=None, c_log=None, cz=None):
        self.cf = np.asarray(cf); self.al = alpha
        self.cfd = C.chebder(self.cf); self.cfdd = C.chebder(self.cfd); self.cfddd = C.chebder(self.cfdd)
        self.cr = None if cr is None else np.asarray(cr)
        self.cz = None if cz is None else np.asarray(cz)
        self.c_log = c_log

    def G(self, u):  return u * C.chebval(2 * u - 1, self.cf)
    def G1(self, u): return C.chebval(2 * u - 1, self.cf) + 2 * u * C.chebval(2 * u - 1, self.cfd)
    def G2(self, u): return 4 * C.chebval(2 * u - 1, self.cfd) + 4 * u * C.chebval(2 * u - 1, self.cfdd)
    def G3(self, u): return 12 * C.chebval(2 * u - 1, self.cfdd) + 8 * u * C.chebval(2 * u - 1, self.cfddd)

    def fpos(self, s): return -1 + self.G(s ** self.al)

    def gpos(self, s):
        s = np.asarray(s); out = np.zeros(s.shape, dtype=np.result_type(s, self.cf, self.al))
        m = np.real(s) > 0; u = s[m] ** self.al
        out[m] = s[m] / (self.al * u * self.G1(u)); return out

    def inv_pos(self, y):
        """s in (0,1] with f(s) = y, y real in (-1, Re f(1)];  complex parameters allowed"""
        y = np.asarray(y, float); t = 1 + y
        ug = np.linspace(0, 1, 20001); Gg = np.real(self.G(ug))
        u = np.interp(t, Gg, ug).astype(np.result_type(self.cf, complex if np.iscomplexobj(self.cf) else float))
        for _ in range(80):
            du = (self.G(u) - t) / self.G1(u)
            u = u - du
            if not np.iscomplexobj(u): u = np.clip(u, 0, 1)
            if np.max(np.abs(du)) < 1e-17: break
        return u ** (1 / self.al)

    def r(self, s): u = s ** self.al; return -self.c_log * np.log(s) + C.chebval(2 * u - 1, self.cr)
    def Z(self, s): u = s ** self.al; return C.chebval(2 * u - 1, self.cz)
    def logdf(self, s): u = s ** self.al; return np.log(self.al) + np.log(self.G1(u)) + (self.al - 1) * np.log(s)


class Colloc:
    """collocation operator w -> I_delta L w on N+1 nodes of [-1,1] (continuous piecewise linear)"""

    def __init__(self, M, N):
        self.M = M; self.N = N; self.d = 2.0 / N; y = np.linspace(-1, 1, N + 1); self.y = y
        f1 = np.real(M.fpos(1.0)); vr = (y > -1) & (y < f1)
        yc = np.clip(y, -1 + 1e-300, f1)
        p = M.inv_pos(yc)
        pr = np.where(vr, p, np.where(y <= -1, 0.0, 1.0))
        gr = M.gpos(pr) * vr
        self.pr = pr; self.vr = vr; self.gr = gr; self.pl = -pr[::-1]; self.gl = gr[::-1]
        self.kr, self.tr = self._lin(pr); self.kl, self.tl = self._lin(self.pl)

    def _lin(self, p):
        t = (p + 1) / self.d
        k = np.minimum(np.floor(np.real(t)).astype(np.int64), self.N - 1); k = np.maximum(k, 0)
        return k, t - k

    def interp(self, w, k, t): return (1 - t) * w[k] + t * w[k + 1]
    def K(self, w): return self.gr * self.interp(w, self.kr, self.tr) + self.gl * self.interp(w, self.kl, self.tl)
    def Kplus(self, w): return self.gr * self.interp(w, self.kr, self.tr)
    def mass(self, w): return self.d * (w.sum() - 0.5 * (w[0] + w[-1]))

    def density(self, tol=1e-15, maxit=4000, sym=True):
        w = np.ones(self.N + 1, dtype=self.gr.dtype); w[0] = w[-1] = 0
        for it in range(maxit):
            wn = self.K(w); wn = wn / self.mass(wn); e = np.abs(wn - w).max(); w = wn
            if e < tol: break
        return 0.5 * (w + w[::-1]) if sym else w

    def resolvent(self, q, h0, tol=1e-16, maxit=6000):
        """sum_n K^n q, the h0 component removed at each step (q of zero mean)"""
        out = np.zeros_like(q); v = q - self.mass(q) * h0
        for n in range(maxit):
            out = out + v; v = self.K(v); v = v - self.mass(v) * h0
            if self.d * np.abs(v).sum() < tol: break
        return out

    def integrate(self, phi, w, ngeo=70):
        """2 int_0^1 phi(s) w(s) ds for even w (piecewise linear on the nodes), graded near 0"""
        gx, gw = np.polynomial.legendre.leggauss(10); h = self.N // 2; d = self.d
        e = d * 2.0 ** (-np.arange(ngeo, -1, -1.0)); a = e[:-1]; b = e[1:]
        X = (0.5 * (b - a))[:, None] * gx[None, :] + (0.5 * (a + b))[:, None]; Wq = (0.5 * (b - a))[:, None] * gw[None, :]
        tot = np.sum(phi(X) * (w[h] + (w[h + 1] - w[h]) * X / d) * Wq)
        a = self.y[h + 1:-1]; b = self.y[h + 2:]
        X = (0.5 * d) * gx[None, :] + (0.5 * (a + b))[:, None]; Wq = (0.5 * d) * gw[None, :]
        wl = w[h + 1:-1][:, None]; wr = w[h + 2:][:, None]
        tot = tot + np.sum(phi(X) * (wl + (wr - wl) * (X - a[:, None]) / d) * Wq)
        return 2 * tot

    def Ldot_h(self, h0, vfun):
        """-(L(v h0))' at the nodes, v given on (0,1] (odd extension), h0 even"""
        vr = np.where(self.vr, vfun(np.maximum(np.real(self.pr), 1e-300)), 0.0)
        F = vr * self.Kplus(h0); F = F - F[::-1]
        q = np.zeros_like(F); q[1:-1] = -(F[2:] - F[:-2]) / (2 * self.d); return q


def spline_even(y, w):
    """cubic spline of node values w on [-1,1] (not-a-knot)"""
    return CubicSpline(y, w)


def apply_L(M, F, y):
    """(L F)(y) for the odd map M (real parameters) and a callable F on [-1,1]"""
    y = np.asarray(y, float); f1 = M.fpos(1.0)
    out = np.zeros_like(y)
    m = (y > -1) & (y < f1)
    s = M.inv_pos(y[m]); out[m] += M.gpos(s) * F(s)
    yl = -y; ml = (yl > -1) & (yl < f1)
    s = M.inv_pos(yl[ml]); out[ml] += M.gpos(s) * F(-s)
    return out


def op_derivs(make_model, F, y, delta=1e-3):
    """first and second parameter derivatives of eps -> (L_eps F)(y), fourth order central differences"""
    L = {k: apply_L(make_model(k * delta), F, y) for k in (-2, -1, 1, 2)}
    L0 = apply_L(make_model(0.0), F, y)
    d1 = (L[-2] - 8 * L[-1] + 8 * L[1] - L[2]) / (12 * delta)
    d2 = (-L[-2] + 16 * L[-1] - 30 * L0 + 16 * L[1] - L[2]) / (12 * delta ** 2)
    return d1, d2


class Colloc3:
    """collocation with cubic splines: (K w)(y_i) = sum_branches g(psi(y_i)) S_w(psi(y_i)),
    S_w the not-a-knot cubic spline through the node values w.  Complex parameters are handled
    to first order in the imaginary part (complex step)."""

    def __init__(self, M, N):
        self.M = M; self.N = N; self.d = 2.0 / N; y = np.linspace(-1, 1, N + 1); self.y = y
        f1 = np.real(M.fpos(1.0)); vr = (y > -1) & (y < f1)
        p = M.inv_pos(np.clip(y, -1 + 1e-300, f1))
        pr = np.where(vr, p, np.where(y <= -1, 0.0, 1.0))
        self.gr = M.gpos(pr) * vr; self.gl = self.gr[::-1]
        self.xr = np.real(pr); self.xi = np.imag(pr) if np.iscomplexobj(pr) else None
        self.cplx = np.iscomplexobj(self.gr)

    def spl(self, w): return CubicSpline(self.y, w)

    def _eval(self, S, x, xi):
        v = S(x)
        if xi is not None: v = v + 1j * xi * S(x, 1)
        return v

    def K(self, w):
        S = self.spl(w)
        vr = self._eval(S, self.xr, self.xi)
        vl = self._eval(S, -self.xr, None if self.xi is None else -self.xi)
        return self.gr * vr + self.gl[::-1][::-1] * vl[::-1][::-1] if False else self.gr * vr + (self.gr * vl)[::-1]

    def mass(self, w): return self.spl(w).integrate(-1, 1)

    def density(self, tol=1e-15, maxit=4000, sym=True):
        w = np.ones(self.N + 1, dtype=self.gr.dtype); w[0] = w[-1] = 0
        for it in range(maxit):
            wn = self.K(w); wn = wn / self.mass(wn); e = np.abs(wn - w).max(); w = wn
            if e < tol: break
        return 0.5 * (w + w[::-1]) if sym else w

    def resolvent(self, q, h0, tol=1e-16, maxit=6000):
        out = np.zeros_like(q); v = q - self.mass(q) * h0
        for n in range(maxit):
            out = out + v; v = self.K(v); v = v - self.mass(v) * h0
            if self.d * np.abs(v).sum() < tol: break
        return out

    def integrate(self, phi, w, ngeo=70, npts=8):
        """2 int_0^1 phi(s) S_w(s) ds for even w, Gauss on cells, geometric grading near 0"""
        S = self.spl(w); gx, gw = np.polynomial.legendre.leggauss(npts); d = self.d
        e = d * 2.0 ** (-np.arange(ngeo, -1, -1.0)); a = e[:-1]; b = e[1:]
        X = (0.5 * (b - a))[:, None] * gx[None, :] + (0.5 * (a + b))[:, None]; Wq = (0.5 * (b - a))[:, None] * gw[None, :]
        tot = np.sum(phi(X) * S(X) * Wq)
        a = self.y[self.N // 2 + 1:-1]; b = self.y[self.N // 2 + 2:]
        X = (0.5 * d) * gx[None, :] + (0.5 * (a + b))[:, None]; Wq = (0.5 * d) * gw[None, :]
        tot = tot + np.sum(phi(X) * S(X) * Wq)
        return 2 * tot

    def L1norm(self, w, npts=4):
        S = self.spl(w); gx, gw = np.polynomial.legendre.leggauss(npts)
        a = self.y[:-1]; X = (0.5 * self.d) * gx[None, :] + (a + 0.5 * self.d)[:, None]
        return np.sum(np.abs(S(X)) * (0.5 * self.d) * gw[None, :])

    def Ldot_h(self, h0, vfun):
        """-(L(v h0))' at the nodes (spline derivative), v odd given on (0,1], h0 even"""
        S = self.spl(h0)
        vr = np.where(self.gr != 0, vfun(np.maximum(self.xr, 1e-300)), 0.0)
        F = self.gr * vr * S(self.xr); F = F - F[::-1]
        return -CubicSpline(self.y, F)(self.y, 1)
