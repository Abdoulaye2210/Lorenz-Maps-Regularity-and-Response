"""The model map f_L with its roof r_L and observable Z_L, the families (A) and (B), and averages with their
derivatives in the parameter, for the solver of orbitmesh.py."""
import json, pathlib, numpy as np
from math import factorial, comb
from orbitmesh import *
from orbitmesh import _clenshaw
m = json.load(open(pathlib.Path(__file__).resolve().parent.parent/'model/model.json'))
cfL = np.array([LD(x) for x in m['f_cheb']]); crL = np.array([LD(x) for x in m['r_cheb']]); czL = np.array([LD(x) for x in m['Z_cheb']])
LU = (LD(-11) + np.sqrt(LD(1201))) / 2; AL = (LD(8) / 3) / LU; BETA = 1 / AL - 1


def famA(e=0.0):
    """family (A) at the parameter e, with its expansion around e"""
    return cheb_family([cfL * (1 - LD(e)), -cfL], [AL])
def famB(e=0.0): return cheb_family([cfL], [AL + LD(e), LD(1)])


def series_logdf(F, s, D):
    """Taylor coefficients in eps (order 0..D) of log f_eps'(s) and of u_eps = s^alpha_eps"""
    s = np.asarray(s, dtype=LD); S = Ser(D, float); K = [S.ix[(n, 0)] for n in range(D + 1)]
    a = np.zeros((S.M, 1))
    for i, v in enumerate(F.a[:D + 1]): a[S.ix[(i, 0)]] = v
    ls = np.asarray(np.log(s), float); e = a * ls[None, :]; e[0] = 0
    U = S.exp0(e) * np.asarray(s ** F.a[0], float); u0 = U[0].copy(); dU = U.copy(); dU[0] = 0
    acc = np.zeros_like(U); pw = S.const(np.ones(s.size)); uL = s ** F.a[0]
    for m in range(D + 1):
        g = [np.asarray(v, float) for v in F.taylor(uL, m + 1)]
        for i in range(min(len(g), D + 1)):
            for (p, q), k in S.ix.items():
                if q == 0 and p + i <= D: acc[S.ix[(p + i, 0)]] += g[i] * (m + 1) * pw[k]
        pw = S.mul(pw, dU)
    g0 = acc[0].copy(); q = acc / g0; q[0] = 0; L = S.log1(q); L[0] = np.log(g0)
    A = np.zeros_like(U); A[:] = a / a[0]; A[0] = 0; LA = S.log1(A); LA[0] = np.log(a[0])
    out = L + LA + a * ls[None, :]; out[0] -= ls
    return np.array([out[k] for k in K]), np.array([U[k] for k in K])


def series_cheb(coef, U, D):
    """Taylor coefficients in eps of sum_k c_k(eps) T_k(2 u_eps - 1), coef[i] = coefficients of eps^i"""
    S = Ser(D, float); K = [S.ix[(n, 0)] for n in range(D + 1)]; X = np.zeros((S.M, U.shape[1])); coef = [np.asarray(c, float) for c in coef]
    for n in range(D + 1): X[K[n]] = 2 * U[n]
    X[0] -= 1; nk = max(len(c) for c in coef); Tm = S.const(np.ones(U.shape[1])); T1 = X.copy(); out = np.zeros_like(X)
    def add(k, T):
        for i, c in enumerate(coef):
            if k < len(c) and i <= D:
                for n in range(D + 1 - i): out[K[n + i]] += c[k] * T[K[n]]
    add(0, Tm); add(1, T1)
    for k in range(2, nk): T2 = 2 * S.mul(X, T1) - Tm; add(k, T2); Tm, T1 = T1, T2
    return np.array([out[k] for k in K])


def averages(M, cr=None, cz=None, clog=None):
    """derivatives at eps = 0 of lambda, rbar, Lambda = lambda/rbar (and nu = Zbar/rbar); the roof is
    -clog(eps) log s + sum cr_k(eps) T_k(2u-1), the observable sum cz_k(eps) T_k(2u-1)"""
    D = M.D; ph, U = series_logdf(M.F, M.y, D); fl = {'lam': ph}
    if cr is not None:
        cl = clog or [1 / LU]; R = series_cheb(cr, U, D); ls = np.log(M.y)
        for i, c in enumerate(cl[:D + 1]): R[i] -= c * ls
        fl['r'] = R
    if cz is not None: fl['Z'] = series_cheb(cz, U, D)
    out = {}
    for k, P in fl.items():
        out[k] = [float(factorial(n) * sum(M.integral(np.asarray(P[n - j], float) * M.H[M.T.ix[(j, 0)]]) for j in range(n + 1))) for n in range(D + 1)]
    def quot(a, b):
        q = []
        for n in range(D + 1): q.append((a[n] - sum(comb(n, j) * q[j] * b[n - j] for j in range(n))) / b[0])
        return q
    if 'r' in out: out['Lam'] = quot(out['lam'], out['r'])
    if 'Z' in out: out['nu'] = quot(out['Z'], out['r'])
    return out


def L1norm(M, v, nsub=40):
    """L^1 norm on [-1,1]; elements on which the interpolant changes sign are split into nsub equal parts"""
    V = v.reshape(M.Ne, M.P + 1); tot = np.sum(np.abs(np.sum(V * M.W, 1)))
    ch = np.nonzero((V.min(1) < 0) & (V.max(1) > 0))[0]
    tot -= np.sum(np.abs(np.sum(V[ch] * M.W[ch], 1)))
    g4, w4 = np.polynomial.legendre.leggauss(6); c = (np.arange(nsub)[:, None] + 0.5 * (1 + g4)[None, :]).ravel() / nsub; xi = 2 * c - 1
    d = xi[:, None] - M.gx; d = np.where(d == 0, 1e-300, d); q = M.bw / d; L = q / q.sum(1, keepdims=True); ww = np.tile(w4, nsub) / nsub
    tot += np.sum(np.abs(V[ch] @ L.T) @ ww * np.asarray(M.half[ch], float)); return 2 * tot


def quadrature(meshes, ng=8, lo=0.0, hi=1.0):
    """Gauss points and weights on the common refinement of several meshes, restricted to [lo, hi]"""
    b = np.unique(np.concatenate([m.br for m in meshes])); b = b[(b > lo) & (b < hi)]; b = np.concatenate([[LD(lo)], b, [LD(hi)]])
    keep = np.concatenate([[True], np.diff(b) > 1e-18]); b = b[keep]; g, w = np.polynomial.legendre.leggauss(ng); h = np.diff(b) / 2
    x = np.where(g[None, :] <= 0, b[:-1, None] + h[:, None] * (1 + g.astype(LD))[None, :], b[1:, None] - h[:, None] * (1 - g.astype(LD))[None, :])
    return x, (h[:, None] * w[None, :]).astype(float), b


def l1_combination(parts, ng=8, nsub=12, lo=0.0, hi=1.0):
    """L^1 norm on [-1,1] (twice the integral over [lo,hi]) of sum_i c_i v_i, parts = [(c_i, mesh_i, nodal values)];
    sub-elements on which the sum changes sign are divided into nsub equal parts"""
    ms = list({id(m): m for _, m, _ in parts}.values()); x, w, b = quadrature(ms, ng, lo, hi)
    def ev(X):
        loc = {id(m): m.locate(X.ravel()) for m in ms}; tot = np.zeros(X.size)
        for c, m, v in parts: tot += c * m.evaluate(v, None, loc[id(m)])
        return tot.reshape(X.shape)
    V = ev(x); I = np.abs(np.sum(V * w, 1)); ch = np.nonzero((V.min(1) < 0) & (V.max(1) > 0))[0]
    if len(ch):
        g, wg = np.polynomial.legendre.leggauss(ng); fr = ((np.arange(nsub)[:, None] + 0.5 * (1 + g)[None, :]) / nsub).ravel(); wf = np.tile(wg, nsub) / (2 * nsub)
        X = b[ch][:, None] + (b[ch + 1] - b[ch])[:, None] * fr[None, :]; I[ch] = np.sum(np.abs(ev(X)) * wf, 1) * (b[ch + 1] - b[ch]).astype(float)
    return 2 * float(np.sum(I))
