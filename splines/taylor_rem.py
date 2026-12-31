"""Taylor remainders R_n(eps) = h_eps - sum_{j<=n} eps^j/j! h^[j] of the invariant density of f_L along the
families (A) and (B) (Theorem D), cubic spline collocation on N cells, with h^[j] computed with exact
parameter derivatives of the discretised operator (exact_ops.py): L^1 norms for n = 0..4 and the norm
of (R_3)' in L^1, which bounds twice the uniform norm of R_3.  Also the differences of order five in L^1
and of order four in the W^{1,1} seminorm, which do not use the h^[j].  Floating point.
Usage: python taylor_rem.py [N]"""
import numpy as np, json, sys, time
from math import comb, factorial
from scipy.interpolate import CubicSpline
from resp3_common import model, Colloc3
from exact_ops import AnColloc
N = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
EPS = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]
DEL = [float(x) for x in 4e-3 * 2.0 ** (-np.arange(0, 7))]
y = np.linspace(-1, 1, N + 1)
gx, gw = np.polynomial.legendre.leggauss(4); d = 2.0 / N
X = ((0.5 * d) * gx[None, :] + (y[:-1] + 0.5 * d)[:, None]).ravel(); W = np.broadcast_to((0.5 * d) * gw[None, :], (N, 4)).ravel()
def norms(w):
    S = CubicSpline(y, w); return float(np.sum(np.abs(S(X)) * W)), float(np.sum(np.abs(S(X, 1)) * W)), float(np.abs(w).max())
out = {'N': N, 'eps': EPS, 'delta': DEL}
for fam in 'AB':
    t0 = time.time()
    P = AnColloc(lambda e: model(fam, e), N, k=3); P.setup(r=0.005, M=32); res = P.response(nmax=4); hs = res['h']
    out['h4norm_' + fam] = res['L1'][4]
    cache = {0.0: hs[0]}
    def dens(e):
        if e not in cache: cache[e] = Colloc3(model(fam, e), N).density().real
        return cache[e]
    rows = []
    for e in EPS:
        r = []
        for s in (1, -1):
            es = s * e; acc = dens(es).copy(); nr = []
            for j in range(5):
                acc = acc - es ** j / factorial(j) * hs[j]; nn = norms(acc); nr.append(nn[0])
                if j == 3: r3 = [nn[1], nn[2]]
            r.append(nr + r3)
        rows.append(r)
        print(fam, '%.0e' % e, 'L1 R_0..R_4, |R_3\'|_1, sup R_3:', ' '.join('%.3e' % v for v in r[0]), '|', ' '.join('%.3e' % v for v in r[1]), flush=True)
    out[fam] = rows
    dd = []
    for dl in DEL:
        rr = []
        for s in (1, -1):
            u5 = sum((-1) ** (5 - j) * comb(5, j) * dens(s * j * dl) for j in range(6)); u4 = sum((-1) ** (4 - j) * comb(4, j) * dens(s * j * dl) for j in range(5))
            rr.append([norms(u5)[0], norms(u4)[1], norms(u4)[2]])
        dd.append(rr)
    out['diff_' + fam] = dd
    print(fam, 'differences of order five in L1:', ' '.join('%.3e' % v[0][0] for v in dd), '| minus side', ' '.join('%.3e' % v[1][0] for v in dd))
    print(fam, 'order four, |D\'|_1:', ' '.join('%.3e' % v[0][1] for v in dd), '| minus side', ' '.join('%.3e' % v[1][1] for v in dd), '%.0fs' % (time.time() - t0), flush=True)
json.dump(out, open('../splines_results/taylor_rem.json', 'w'), indent=1)
