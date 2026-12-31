"""First-order response for the odd maps f(s) = -1 + a s^alpha on (0,1], alpha >= 1/2, along a(1-eps).
The derivative h^[1] has terms (y_n - y)^(beta-1), which are integrable but nearly not for alpha close to 1.  We therefore work
with the distribution function Phi_eps(y) = int_0^y h_eps, which is odd and satisfies, for 0 < y < 1,
   Phi_eps(y) = Phi_eps(psi_eps(y)) - Phi_eps(psi_eps(-y)),   psi_eps(y) = ((1+y)/(a(1-eps)))^(1/alpha),   psi = 1 above f(1),
and with its derivative Phi1 = d Phi_eps/d eps at 0, which satisfies the equation obtained by differentiation.  L^1 norms of the
densities are total variations of these functions.  In the last element at a singular point values are interpolated linearly
in tau^beta, tau the distance to the point."""
import numpy as np
from flmodel import *
def fam1(al, a, e): return power_family([[(LD(a) * (1 - LD(e)), 1)]], [LD(al)])

def grid(M, node, cum):
    x = np.concatenate([[M.br[0]], np.concatenate([M.Y, M.br[1:, None]], 1).ravel()]); v = np.concatenate([[cum[0]], np.concatenate([node, cum[1:, None]], 1).ravel()]); return x, v

def interp_smooth(M, node, x):
    e, L = M.locate(x); return np.einsum('ep,ep->e', node[e], L)

class Dist:
    """the distribution function of the density of an OrbitMesh with D = 0, at the nodes and at the break points"""
    def __init__(s, M):
        s.M = M; P = M.P; gx = M.gx; inv = np.linalg.inv(np.vander(gx, P + 1, increasing=True))
        I = np.array([(gx ** (k + 1) - (-1.0) ** (k + 1)) / (k + 1) for k in range(P + 1)]).T @ inv          # int_{-1}^{gx_i} of the interpolant
        v = M.H[0].reshape(M.Ne, P + 1); hf = np.asarray(M.half, float); mass = (v * M.W).sum(1); s.cum = np.r_[0.0, np.cumsum(mass)]
        s.node = s.cum[:-1, None] + hf[:, None] * (v @ I.T); s.tot = s.cum[-1]; s.node *= 0.5 / s.tot; s.cum *= 0.5 / s.tot
    def grid(s): return grid(s.M, s.node, s.cum)

class First:
    """Phi1 on the mesh of M (density at eps = 0)"""
    def __init__(s, M, al, a, tol=1e-13):
        s.M = M; P = M.P; s.b = 1 / float(al) - 1; br = M.br; ne = M.Ne
        s.sideL = np.zeros(ne, bool); s.sideR = np.zeros(ne, bool)                    # last element left of (right of) a singular point
        for n, y, d, yd in M.orbit:
            i = int(np.argmin(np.abs(br - abs(y))))
            if y > 0 and i > 0: s.sideL[i - 1] = True
            if y < 0 and i < ne: s.sideR[i] = True
        y = M.y; ia = 1 / LD(al); s.top = y >= M.F.f(LD(1))
        xp = np.where(s.top, LD(1), ((1 + y) / LD(a)) ** ia); xm = ((1 - y) / LD(a)) ** ia; hv = lambda x: M.evaluate(M.H[0], x)
        s.src = np.where(s.top, 0.0, hv(xp) * np.asarray(xp * ia, float)) - hv(xm) * np.asarray(xm * ia, float)
        s.lp = s.locate(xp); s.lm = s.locate(xm); v = np.zeros(M.Nn); s.res = []
        for it in range(3000):
            w = np.where(s.top, 0.0, s.apply(v, s.lp)) - s.apply(v, s.lm) + s.src; s.res.append(np.max(np.abs(w - v))); v = w
            if s.res[-1] < tol: break
        s.v = v; s.node = v.reshape(ne, P + 1); s.cum = s.breaks()
    def locate(s, x):
        M = s.M; e, L = M.locate(x); L = L.copy(); P = M.P
        for side, z0, near, far in ((s.sideL, M.br[1:], P, 0), (s.sideR, M.br[:-1], 0, P)):
            k = np.nonzero(side[e])[0]
            if len(k):
                ek = e[k]; t = np.asarray(np.abs(z0[ek] - x[k]), float) ** s.b; tn = np.asarray(np.abs(z0[ek][:, None] - M.Y[ek]), float) ** s.b
                lam = (t - tn[:, near]) / (tn[:, far] - tn[:, near]); L[k] = 0; L[k, near] = 1 - lam; L[k, far] = lam
        return e, L
    def apply(s, v, loc): e, L = loc; return np.einsum('ep,ep->e', v.reshape(s.M.Ne, s.M.P + 1)[e], L)
    def at(s, x): return s.apply(s.v, s.locate(np.asarray(x, dtype=LD)))
    def breaks(s):
        """values at the break points: extrapolated in tau^beta at singular points, else from the interpolants"""
        M = s.M; ne = M.Ne; P = M.P; b = s.b; out = np.zeros(ne + 1)
        qR = M.bw / (1.0 - M.gx); qR = qR / qR.sum(); qL = M.bw / (-1.0 - M.gx); qL = qL / qL.sum(); vR = s.node @ qR; vL = s.node @ qL
        def sing(z, i, j):
            ti = np.asarray(np.abs(z - M.Y[:, i]), float) ** b; tj = np.asarray(np.abs(z - M.Y[:, j]), float) ** b; return (s.node[:, i] * tj - s.node[:, j] * ti) / (tj - ti)
        sL = sing(M.br[1:], P, 0); sR = sing(M.br[:-1], 0, P); a, c = s.sideL[:-1], s.sideR[1:]
        out[1:-1] = np.where(~a & ~c, 0.5 * (vR[:-1] + vL[1:]), np.where(a & ~c, vL[1:], np.where(~a & c, vR[:-1], 0.5 * (sL[:-1] + sR[1:])))); return out
    def grid(s): return grid(s.M, s.node, s.cum)

def tv(x, v): i = np.argsort(np.asarray(x), kind='stable'); return 2 * float(np.sum(np.abs(np.diff(v[i]))))

def error(first, dp, dm, delta):
    """|| (h_delta - h_{-delta})/(2 delta) - h^[1] ||_1 as the total variation on the union of the three meshes; also |Delta_delta|_1"""
    X = np.unique(np.concatenate([first.grid()[0], dp.grid()[0], dm.grid()[0]])); X = X[(X > 0) & (X < 1)]
    D = (interp_smooth(dp.M, dp.node, X) - interp_smooth(dm.M, dm.node, X)) / (2 * float(delta)); return tv(X, D - first.at(X)), tv(X, D)
