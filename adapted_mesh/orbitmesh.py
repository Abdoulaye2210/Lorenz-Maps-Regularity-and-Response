"""Densities of odd Lorenz maps on a mesh adapted to the endpoint orbits.

f_eps(s) = -1 + G_eps(s^alpha_eps) on (0,1], extended as an odd map.  The invariant density h_eps is even, and
its only singularities of order beta = 1/alpha - 1 sit at the points y_n = f^n(1) and at -y_n.  The mesh on [0,1]
has these points among its break points and is graded geometrically towards each of them, on the side where the
singular term lives.  On every element a function is given by its values at Gauss-Legendre nodes.

The unknowns are all mixed derivatives  h_{n,j} = d_eps^n d_y^j h_eps(y) / (n! j!)  with n + j <= D at eps = 0.
They satisfy a linear system, obtained by inserting the Taylor polynomials of the inverse branches
X(eps, y) and of the weights W = dX/dy in  h_eps(y) = sum over branches of W h_eps(X).  No function is ever
differentiated numerically.  Positions are computed in extended precision.  Floating point, not rigorous."""
import numpy as np
from math import factorial, comb
from numpy.polynomial import chebyshev as C
LD = np.longdouble


# ---------------------------------------------------------------- truncated power series in (eps, eta)
class Ser:
    """monomials eps^i eta^j, i + j <= D; a series is an array of shape (number of monomials, number of points)"""
    def __init__(self, D, dtype=LD):
        self.D = D; self.dt = dtype
        self.mon = [(i, t - i) for t in range(D + 1) for i in range(t, -1, -1)]
        self.ix = {m: k for k, m in enumerate(self.mon)}; self.M = len(self.mon)
        self.tab = [(self.ix[a], self.ix[b], self.ix[(a[0] + b[0], a[1] + b[1])]) for a in self.mon for b in self.mon if sum(a) + sum(b) <= D]

    def const(self, c): z = np.zeros((self.M,) + np.shape(c), dtype=self.dt); z[0] = c; return z

    def mul(self, a, b):
        out = np.zeros(np.broadcast_shapes(a.shape, b.shape), dtype=self.dt)
        for p, q, r in self.tab: out[r] += a[p] * b[q]
        return out

    def exp0(self, a):
        """exp of a series without constant term"""
        out = self.const(np.ones(a.shape[1:], dtype=self.dt)); t = out.copy()
        for k in range(1, self.D + 1): t = self.mul(t, a) / k; out = out + t
        return out

    def log1(self, a):
        """log(1 + a), a without constant term"""
        out = np.zeros_like(a); t = self.const(np.ones(a.shape[1:], dtype=self.dt))
        for k in range(1, self.D + 1): t = self.mul(t, a); out = out + (t / k if k % 2 else -t / k)
        return out


# ---------------------------------------------------------------- families of maps
class Family:
    """G_eps(u) = sum_i eps^i G_i(u), alpha_eps = sum_i eps^i a_i.  taylor(u, m): list over i of G_i^(m)(u)/m!"""
    def __init__(self, taylor, alpha):
        self.taylor = taylor; self.a = [LD(x) for x in alpha]; self.al = self.a[0]

    def G(self, u): return self.taylor(u, 0)[0]
    def G1(self, u): return self.taylor(u, 1)[0]
    def f(self, s): return -1 + self.G(s ** self.al)
    def df(self, s): u = s ** self.al; return self.al * u / s * self.G1(u)
    def logdf(self, s): return np.log(self.al) + np.log(self.G1(s ** self.al)) + (self.al - 1) * np.log(s)

    def inv(self, t):
        """u in (0,1] with G(u) = t (extended precision)"""
        t = np.asarray(t, dtype=LD); ug = np.linspace(0, 1, 20001); Gg = np.asarray(self.G(ug.astype(LD)), float)
        u = np.interp(np.asarray(t, float), Gg, ug).astype(LD); s = t / self.G1(LD(0)); u = np.where(t < 1e-4, s, u)
        for _ in range(60):
            du = (self.G(u) - t) / self.G1(u); u = np.clip(u - du, LD(0), LD(1))
            if np.max(np.abs(du) / np.maximum(u, LD(1e-300))) < 1e-18: break
        return u


def cheb_family(coef, alpha):
    """G_eps(u) = u S_eps(2u-1), S_eps the Chebyshev series with coefficients sum_i eps^i coef[i]"""
    coef = [np.array(c, dtype=LD) for c in coef]; ders = {}
    def cder(i, m):
        if (i, m) not in ders:
            c = coef[i]
            for _ in range(m): c = _chebder(c)
            ders[(i, m)] = c
        return ders[(i, m)]
    def taylor(u, m):
        out = []; x = 2 * u - 1
        for i in range(len(coef)):
            v = u * _clenshaw(cder(i, m), x) * LD(2) ** m
            if m: v = v + m * _clenshaw(cder(i, m - 1), x) * LD(2) ** (m - 1)
            out.append(v / LD(factorial(m)))
        return out
    return Family(taylor, alpha)


def _chebder(c):
    n = len(c) - 1
    if n < 1: return np.zeros(1, dtype=LD)
    d = np.zeros(n + 2, dtype=LD)
    for k in range(n - 1, -1, -1): d[k] = d[k + 2] + 2 * (k + 1) * c[k + 1]
    d[0] = d[0] / 2; return d[:n]


def _clenshaw(c, x):
    b1 = np.zeros(np.shape(x), dtype=LD); b2 = b1
    for ck in c[:0:-1]: b1, b2 = 2 * x * b1 - b2 + ck, b1
    return x * b1 - b2 + c[0]


def power_family(terms, alpha):
    """G_eps(u) = sum_i eps^i sum of a u^m; terms[i] = list of (a, m)"""
    terms = [[(LD(a), m) for a, m in T] for T in terms]
    def taylor(u, k):
        out = []
        for T in terms:
            v = np.zeros(np.shape(u), dtype=LD)
            for a, m in T:
                if m >= k: v = v + a * comb(m, k) * (np.ones(np.shape(u), dtype=LD) if m == k else u ** (m - k))
            out.append(v)
        return out
    return Family(taylor, alpha)


# ---------------------------------------------------------------- the orbit of 1
def orbit(F, nmax, dmax=1e14):
    """n, y_n, (f^n)'(1), d y_n / d eps for n = 0, 1, ...; stops when (f^n)'(1) > dmax"""
    y, d, yd = LD(1), LD(1), LD(0); out = [(0, y, d, yd)]
    for n in range(1, nmax + 1):
        s = abs(y); sg = 1 if y > 0 else -1; u = s ** F.al
        Gi = F.taylor(u, 0); G1 = F.taylor(u, 1)[0]; fp = F.al * u / s * G1
        v = Gi[1] if len(Gi) > 1 else LD(0)
        if len(F.a) > 1: v = v + F.a[1] * G1 * u * np.log(s)
        yd = fp * yd + sg * v; d = d * fp; y = sg * (-1 + Gi[0])
        out.append((n, y, d, yd))
        if d > dmax: break
    return out


# ---------------------------------------------------------------- the mesh
def make_mesh(F, nmax=60, dmax=1e13, tmin=1e-12, hmax=0.04, t0=1e-22, ratio=1.0, extra=()):
    """break points on [0,1].  Singular points: y_n = f^n(1) (singular from the left) and, by symmetry, -y_n (singular
    from the right), n = 0, 1, ...; and 0, because of the logarithm in the averages.  Every element [p,q] satisfies
    q - p <= ratio * (distance to the nearest point below p that is singular from the right) and
    q - p <= ratio * (distance to the nearest point above q that is singular from the left), or q - p <= tmin."""
    O = orbit(F, nmax, dmax); pts = {LD(0): [False, True]}
    for n, y, d, yd in O:
        q = pts.setdefault(abs(y), [False, False])
        if y > 0: q[0] = True
        else: q[1] = True
    for z, L, R in extra: pts[LD(z)] = [L, R]
    zs = sorted(pts); keep = [zs[0]]                                          # points closer than 1e-13 are merged
    for z in zs[1:]:
        if z - keep[-1] < 1e-13 and keep[-1] > 0: pts[keep[-1]] = [pts[keep[-1]][q] or pts[z][q] for q in (0, 1)]
        else: keep.append(z)
    if keep[-1] != 1: keep[-1] = LD(1)
    zs = keep; nz = len(zs); lo = [None] * nz; hi = [None] * nz; c = None
    for i, z in enumerate(zs):
        if pts[z][1]: c = z
        lo[i] = c
    c = LD(4)
    for i in range(nz - 1, -1, -1):
        if pts[zs[i]][0]: c = zs[i]
        hi[i] = c
    br = [zs[0]]
    for i in range(nz - 1):
        A, B, zl, zh = zs[i], zs[i + 1], lo[i], hi[i + 1]; st = [(A, B)]; out = []
        while st:
            p, q = st.pop(); l = q - p; tm = t0 if p == 0 else tmin
            if l > hmax or (l > tm and (l > ratio * (p - zl) or l > ratio * (zh - q))):
                m = (p + q) / 2; st.append((m, q)); st.append((p, m))
            else: out.append(q)
        out[-1] = B; br += out
    return np.array(br, dtype=LD), O


_C = r"""
#include <stdint.h>
void transport(int64_t n, const int64_t *idx, const int64_t *e, const double *L, int64_t p1, const double *V, int64_t nf,
               const double *P, int64_t M, int64_t nt, const int64_t *tm, double *out){
  for (int64_t i = 0; i < n; i++){
    double v[64]; for (int64_t f = 0; f < nf; f++) v[f] = 0;
    const double *W = V + e[i] * p1 * nf, *l = L + i * p1, *Pi = P + i * (P1D) * M; double *o = out + idx[i] * nf;
    for (int64_t p = 0; p < p1; p++) for (int64_t f = 0; f < nf; f++) v[f] += l[p] * W[p * nf + f];
    for (int64_t k = 0; k < nt; k++){ const int64_t *q = tm + 4 * k; o[q[0]] += v[q[1]] * Pi[q[2] * M + q[3]]; }
  }
}
"""
_L = {}
def _lib(D=None):
    """the compiled kernel; P1D = D + 1 is passed through the number of monomials"""
    if "lib" not in _L:
        import ctypes, subprocess, tempfile, os
        d = tempfile.mkdtemp(); src = _C.replace("(P1D)", "(M == 1 ? 1 : M == 3 ? 2 : M == 6 ? 3 : M == 10 ? 4 : M == 15 ? 5 : 6)")
        open(d + "/k.c", "w").write(src); subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", "-o", d + "/k.so", d + "/k.c"], check=True)
        lib = ctypes.CDLL(d + "/k.so"); I = np.ctypeslib.ndpointer(np.int64, flags="C"); R = np.ctypeslib.ndpointer(float, flags="C"); q = ctypes.c_int64
        lib.transport.argtypes = [q, I, I, R, q, R, q, R, q, q, I, R]; lib.transport.restype = None; _L["lib"] = lib
    return _L["lib"]


class OrbitMesh:
    def __init__(self, F, D=4, P=10, **kw):
        self.F = F; self.D = D; self.P = P
        self.br, self.orbit = make_mesh(F, **kw)
        gx, gw = np.polynomial.legendre.leggauss(P + 1); self.gx = gx; self.gw = gw
        self.bw = np.array([1.0 / np.prod(gx[k] - np.delete(gx, k)) for k in range(P + 1)])
        a, b = self.br[:-1], self.br[1:]; self.half = ((b - a) / 2); self.Ne = len(a)
        # nodes counted from the nearer end of the element, so that small distances keep their relative precision
        X = np.where(gx[None, :] <= 0, a[:, None] + self.half[:, None] * (1 + gx.astype(LD))[None, :], b[:, None] - self.half[:, None] * (1 - gx.astype(LD))[None, :])
        self.Y = X; self.W = (self.half[:, None] * gw[None, :]).astype(float); self.y = X.ravel(); self.w = self.W.ravel(); self.Nn = self.y.size
        self._setup()

    # interpolation from the nodal values -----------------------------------------------------------
    def locate(self, x):
        x = np.asarray(x, dtype=LD); e = np.clip(np.searchsorted(self.br, x, side='right') - 1, 0, self.Ne - 1)
        xi = np.asarray(((x - self.br[e]) / self.half[e] - 1), float)
        d = xi[..., None] - self.gx; hit = d == 0; d = np.where(hit, 1.0, d); q = self.bw / d
        L = q / q.sum(-1, keepdims=True); anyhit = hit.any(-1)
        if anyhit.any(): L = np.where(anyhit[..., None], hit.astype(float), L)
        return e, L

    def evaluate(self, v, x, loc=None):
        """values at x in [-1,1] of the even function with nodal values v (v may have a leading field axis)"""
        e, L = self.locate(np.abs(np.asarray(x, dtype=LD))) if loc is None else loc
        V = v.reshape(v.shape[:-1] + (self.Ne, self.P + 1)); return np.einsum('...ep,ep->...e', V[..., e, :], L)

    def integral(self, v): return 2.0 * np.sum(v * self.w, axis=-1)

    # the operator ------------------------------------------------------------------------------------
    def _setup(self):
        F, D = self.F, self.D; S = Ser(D + 1, float); T = Ser(D, float); self.S = S; self.T = T; y = self.y; a1 = F.f(LD(1)); self.a1 = a1
        self.terms = [(T.ix[(a, b)], T.ix[(n, j)], j, T.ix[(a - n, b)]) for (a, b) in T.mon for n in range(a + 1) for j in range(D - n + 1) if j <= a - n + b]
        self.branches = []; ias = [float(v) for v in F.a]
        for sg, mask in ((1, y < a1), (-1, np.ones(self.Nn, bool))):
            t0 = 1 + sg * y[mask]; u0 = F.inv(t0); lx0 = np.log(u0) / F.al; x0 = np.exp(lx0); n0 = t0.size
            g = [[np.asarray(v, float) for v in F.taylor(u0, m)] for m in range(D + 2)]        # g[m][i] = G_i^(m)(u0)/m!
            uf = np.asarray(u0, float); xf = np.asarray(x0, float); tgt = np.zeros((S.M, n0)); tgt[S.ix[(0, 1)]] = sg; du = np.zeros((S.M, n0))
            for it in range(D + 1):
                acc = np.zeros_like(du); pw = S.const(np.ones(n0))
                for m in range(D + 2):
                    for i in range(min(len(g[m]), D + 2)):
                        if m == 0 and i == 0: continue
                        for (p, q), k in S.ix.items():
                            if p + i + q <= D + 1: acc[S.ix[(p + i, q)]] += g[m][i] * pw[k]
                    if m < D + 1: pw = S.mul(pw, du)
                du = du - (acc - tgt) / g[1][0]; du[0] = 0
            ia = np.zeros((S.M, 1)); r = [1 / ias[0]]                            # reciprocal series of alpha_eps
            for n in range(1, D + 2): r.append(-sum((ias[i] if i < len(ias) else 0.0) * r[n - i] for i in range(1, n + 1)) / ias[0])
            for n in range(D + 2): ia[S.ix[(n, 0)]] = r[n]
            lu = S.log1(du / uf); lu[0] = np.log(uf); lx = S.mul(lu, np.broadcast_to(ia, (S.M, n0))); lx[0] = 0
            X = S.exp0(lx) * xf                                                 # X(eps, eta) = x0 + ...
            Wt = np.zeros((T.M, n0))
            for (i, j), k in T.ix.items(): Wt[k] = sg * (j + 1) * X[S.ix[(i, j + 1)]]
            dX = X[:T.M].copy(); dX[0] = 0; Pj = [Wt]
            for j in range(1, D + 1): Pj.append(T.mul(Pj[-1], dX))
            e, L = self.locate(x0)
            self.branches.append((np.nonzero(mask)[0].astype(np.int64), e.astype(np.int64), np.ascontiguousarray(L), np.ascontiguousarray(np.array(Pj).transpose(2, 0, 1)), xf))

    def apply(self, H):
        """one step of the transport of the array H (fields, nodes) of Taylor coefficients; H may hold the first
        fields only, in the order of self.T.mon, provided that they are closed under the recursion"""
        nf = H.shape[0]; V = np.ascontiguousarray(H.T); out = np.zeros_like(V); T = self.T
        tm = np.array([q for q in self.terms if q[0] < nf and q[1] < nf], dtype=np.int64)
        for idx, e, L, Pj, x0 in self.branches:
            _lib().transport(len(idx), idx, e, L, self.P + 1, V, nf, Pj, T.M, len(tm), tm, out)
        return out.T.copy()

    def solve(self, tol=1e-15, maxit=600, verbose=False):
        """h_{n,j} for n + j <= D; normalisation: integral of h_{0,0} is 1, of h_{n,0}, n >= 1, is 0"""
        T = self.T; H = np.zeros((T.M, self.Nn)); yy = np.asarray(self.y, float)
        H[0] = 15 / 16 * (1 - yy ** 2) ** 2
        lead = [T.ix[(n, 0)] for n in range(self.D + 1)]
        blocks = {n: [T.ix[(n, j)] for j in range(self.D - n + 1)] for n in range(self.D + 1)}
        for it in range(maxit):
            N = self.apply(H); m0 = self.integral(N[0]); 
            for k in blocks[0]: N[k] /= m0
            for n in range(1, self.D + 1):
                c = self.integral(N[lead[n]])
                for j, k in enumerate(blocks[n]): N[k] -= c * N[T.ix[(0, j)]]
            err = max(self.integral(np.abs(N[k] - H[k])) / max(self.integral(np.abs(N[k])), 1e-300) for k in range(T.M)); H = N
            if err < tol: break
        self.H = H; self.iterations = it + 1; self.residual = err; self.m0 = m0
        if verbose: print('nodes %d, elements %d, orbit points %d, iterations %d, last change %.1e, eigenvalue-1 %.1e' % (self.Nn, self.Ne, len(self.orbit) - 1, it + 1, err, m0 - 1))
        return H

    def deriv(self, n, j=0): return self.H[self.T.ix[(n, j)]] * factorial(n) * factorial(j)
    def L1(self, v): return self.integral(np.abs(v))
