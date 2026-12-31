"""Exact parameter derivatives of the discretised problem.

The collocation operator (K_eps w)(y_i) = sum over branches of g_eps(psi_eps(y_i)) S_w(psi_eps(y_i)),
S_w the interpolating spline of the node values w, is made analytic in eps by fixing, at eps = 0,
the polynomial piece of S_w used at each preimage and the set of nodes covered by each branch.
On this analytic branch the density h_eps (the leading eigenvector of K_eps, of mass one) and the
averages are analytic in eps, and their derivatives at eps = 0 are computed exactly, up to rounding,
by the Cauchy integral on a circle |eps| = r with the trapezoidal rule (Lyness and Moler 1967).
To first order this is the complex step derivative.  (In resp3.py the operator derivatives of second and
third order are differences of complex step derivatives; Appendix E.1 of the paper compares the two.)  Non-rigorous numerics."""
import numpy as np
from math import factorial
from scipy.interpolate import CubicSpline, make_interp_spline, PPoly


class AnColloc:
    def __init__(self, model_fn, N, k=3):
        self.model_fn = model_fn; self.N = N; self.k = k
        self.d = 2.0 / N; self.y = np.linspace(-1, 1, N + 1)
        M0 = model_fn(0.0)
        f1 = float(np.real(M0.fpos(1.0)))
        self.vr = (self.y > -1) & (self.y < f1)
        p0 = np.real(M0.inv_pos(self.y[self.vr]))
        self.p0 = p0
        bp = self.pieces(np.zeros(N + 1))[0]
        lens = np.diff(bp); good = np.nonzero(lens > 0)[0]; self.bp = bp
        def index(x):
            i = np.searchsorted(bp, x, side='right') - 1
            return np.clip(i, good[0], good[-1])
        self.ir = index(p0); self.il = index(-p0)
        # quadrature on (0,1] used for the averages (as Colloc3.integrate)
        gx, gw = np.polynomial.legendre.leggauss(8); d = self.d
        e = d * 2.0 ** (-np.arange(70, -1, -1.0)); a = e[:-1]; b = e[1:]
        X1 = (0.5 * (b - a))[:, None] * gx[None, :] + (0.5 * (a + b))[:, None]; W1 = (0.5 * (b - a))[:, None] * gw[None, :]
        a = self.y[N // 2 + 1:-1]; b = self.y[N // 2 + 2:]
        X2 = (0.5 * d) * gx[None, :] + (0.5 * (a + b))[:, None]; W2 = np.broadcast_to((0.5 * d) * gw[None, :], X2.shape)
        self.QX = np.concatenate([X1.ravel(), X2.ravel()]); self.QW = np.concatenate([W1.ravel(), W2.ravel()])
        gx4, gw4 = np.polynomial.legendre.leggauss(4); a = self.y[:-1]
        self.LX = ((0.5 * d) * gx4[None, :] + (a + 0.5 * d)[:, None]).ravel()
        self.LW = np.broadcast_to((0.5 * d) * gw4[None, :], (N, 4)).ravel()

    # ---- splines -------------------------------------------------------------------------
    def pieces(self, w):
        """breakpoints and piecewise polynomial coefficients (highest degree first) of S_w"""
        if self.k == 3:
            S = CubicSpline(self.y, w); return S.x, S.c
        wr = np.real(w); P = PPoly.from_spline(make_interp_spline(self.y, wr, k=5))
        if np.iscomplexobj(w):
            Q = PPoly.from_spline(make_interp_spline(self.y, np.imag(w), k=5)); return P.x, P.c + 1j * Q.c
        return P.x, P.c

    def peval(self, x, c, idx, z):
        t = z - x[idx]; v = c[0, idx]
        for j in range(1, c.shape[0]): v = v * t + c[j, idx]
        return v

    def seval(self, w, X):
        """S_w at real points X (standard evaluation)"""
        x, c = self.pieces(w); idx = np.clip(np.searchsorted(x, X, side='right') - 1, 0, c.shape[1] - 1)
        good = np.nonzero(np.diff(x) > 0)[0]; idx = np.clip(idx, good[0], good[-1])
        return self.peval(x, c, idx, X)

    def mass(self, w):
        x, c = self.pieces(w); L = np.diff(x); k = c.shape[0] - 1
        return sum(c[j] @ (L ** (k - j + 1) / (k - j + 1)) for j in range(k + 1))

    def L1norm(self, w): return np.sum(np.abs(self.seval(w, self.LX)) * self.LW)

    def integrate(self, phi, w):
        """2 int_0^1 phi(s) S_w(s) ds for even w"""
        return 2 * np.sum(phi(self.QX) * self.seval(w, self.QX) * self.QW)

    # ---- the analytic branch of the operator -----------------------------------------------
    def branch(self, eps):
        """preimages and weights at the covered nodes for parameter eps (complex allowed)"""
        M = self.model_fn(eps)
        if eps == 0: z = self.p0.astype(complex)
        else: z = M.inv_pos(self.y[self.vr]).astype(complex)
        u = z ** M.al; g = z / (M.al * u * M.G1(u))
        return M, z, g

    def apply(self, br, w):
        _, z, g = br
        x, c = self.pieces(w)
        out = np.zeros(self.N + 1, dtype=complex)
        out[self.vr] = g * self.peval(x, c, self.ir, z)
        left = np.zeros(self.N + 1, dtype=complex)
        left[self.vr] = g * self.peval(x, c, self.il, -z)
        return out + left[::-1]

    def density(self, br, tol=1e-15, maxit=3000):
        w = np.ones(self.N + 1, dtype=complex); w[0] = w[-1] = 0
        for it in range(maxit):
            wn = self.apply(br, w); wn = wn / self.mass(wn); e = np.abs(wn - w).max(); w = wn
            if e < tol: break
        return 0.5 * (w + w[::-1]), it

    # ---- Cauchy integrals --------------------------------------------------------------------
    def circle(self, r, M):
        return r * np.exp(2j * np.pi * (np.arange(M) + 0.5) / M)

    def cauchy(self, V, E, nmax):
        V = np.asarray(V); M = len(E); sh = (M,) + (1,) * (V.ndim - 1)
        return [factorial(n) * np.sum(V * (E ** (-n)).reshape(sh), axis=0) / M for n in range(nmax + 1)]

    def setup(self, r=0.01, M=32):
        self.E = self.circle(r, M); self.brs = [self.branch(e) for e in self.E]; self.r = r; self.Mc = M
        self.br0 = self.branch(0.0)

    def opder(self, w, nmax=4):
        """K^[n] w at eps = 0, n = 0..nmax: exact derivatives of the analytic branch (Cauchy integral)"""
        return self.cauchy([self.apply(b, w) for b in self.brs], self.E, nmax)

    def fder(self, name, nmax=4):
        """eps-derivatives at 0 of eps -> phi_eps(s) at the quadrature points (phi = logdf, r, Z)"""
        return self.cauchy([getattr(b[0], name)(self.QX) for b in self.brs], self.E, nmax)

    def resolvent(self, q, h0, tol=1e-16, maxit=6000):
        out = np.zeros(self.N + 1, dtype=complex); v = q - self.mass(q) * h0
        for n in range(maxit):
            out = out + v; v = self.apply(self.br0, v); v = v - self.mass(v) * h0
            if self.d * np.abs(v).sum() < tol: break
        return out

    def response(self, nmax=4, observables=('logdf', 'r')):
        """h^[n] from the recursion (I - K) h^[n] = sum_{i>=1} binom(n,i) K^[i] h^[n-i], and the derivatives
        of the averages of the observables (Leibniz rule with the quadrature of integrate)"""
        from math import comb
        h0, it = self.density(self.br0); h0 = h0.real.astype(complex)
        hs = [h0]; KK = {}
        for n in range(1, nmax + 1):
            KK[n - 1] = self.opder(hs[n - 1], nmax - (n - 1))
            q = sum(comb(n, i) * KK[n - i][i] for i in range(1, n + 1))
            hs.append(self.resolvent(q, h0).real.astype(complex))
        S = [self.seval(h, self.QX) for h in hs]
        out = {'h': [h.real for h in hs], 'L1': [self.L1norm(h.real) for h in hs]}
        for o in observables:
            F = self.fder(o, nmax)
            out[o] = [float(np.real(sum(comb(n, j) * 2 * np.sum(F[n - j] * S[j] * self.QW) for j in range(n + 1))))
                      for n in range(nmax + 1)]
        def quot(l, r):
            q = []
            for n in range(len(l)):
                q.append((l[n] - sum(comb(n, j) * q[j] * r[n - j] for j in range(n))) / r[0])
            return q
        if 'logdf' in observables and 'r' in observables: out['Lam'] = quot(out['logdf'], out['r'])
        if 'Z' in observables and 'r' in observables: out['nu'] = quot(out['Z'], out['r'])
        mu = self.mass(self.apply(self.br0, h0)) / self.mass(h0)
        out['mu_minus_1'] = float(abs(mu - 1)); out['iters'] = it
        return out
