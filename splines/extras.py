"""Further numbers used in Sections 10.1 and 10.7 and in Appendix E.4 (non-rigorous unless stated):
(a) variation of the piecewise linear approximation w of the companion paper (certified V(h) bound),
(b) L1 norms of h^(j), j = 1..4, from cubic spline collocation,
(c) minimum derivative of the models at the five values of rho,
(d) sensitivity of Lambda(28) to the degree of the least squares fit."""
import numpy as np, json
from numpy.polynomial import chebyshev as C
from scipy.interpolate import CubicSpline
from lorenzmap2 import Model, Colloc3
from resp3_common import model as fammodel
out = {}
# (a)
W = np.fromfile('../data/density/w_1048576.bin', dtype=np.float64)
cert = json.load(open('../data/density/certified.json'))
out['Vw'] = float(np.abs(np.diff(W)).sum()); out['maxw'] = float(W.max()); out['w0'] = float(W[len(W)//2])
print('V(w)=%.10f max w=%.10f w(0)=%.10f' % (out['Vw'], out['maxw'], out['w0']))
print('certified keys:', list(cert.keys())[:40])
# (b)
for N in [2048, 4096, 8192, 16384]:
    M = fammodel('A', 0.0); P = Colloc3(M, N); h = P.density().real
    S = CubicSpline(P.y, h)
    y = P.y; x = np.linspace(-1, 1, 400001)
    n1 = np.trapezoid(np.abs(S(x, 1)), x); n2 = np.trapezoid(np.abs(S(x, 2)), x); n3 = np.trapezoid(np.abs(S(x, 3)), x)
    # h'''' ~ total variation of the piecewise constant third derivative of the spline
    c3 = S.c[0] * 6.0
    n4 = np.abs(np.diff(c3)).sum()
    out['hnorms_%d' % N] = [n1, n2, n3, n4]
    print('N=%5d  |h\'|=%.6f |h\'\'|=%.6f |h\'\'\'|=%.5f |h\'\'\'\'|=%.3f' % (N, n1, n2, n3, n4), flush=True)
# (c), (d)
RH = [27.5, 27.75, 28.0, 28.25, 28.5]
Qd = '../data/quotient/'
files = {27.5: 'q8_27.5.txt', 27.75: 'q_27.75.txt', 28.0: 'q_28.txt', 28.25: 'q_28.25.txt', 28.5: 'q8_28.5.txt'}
lu = lambda r: (-11 + np.sqrt(81 + 40 * r)) / 2
al = lambda r: (8 / 3) / lu(r)
def fit(r, deg):
    D = np.loadtxt(Qd + files[r]); s, f, rr, Z = D[:, 0], D[:, 1], D[:, 2], D[:, 3]
    u = s ** al(r); V = C.chebvander(2 * u - 1, deg)
    cf = np.linalg.lstsq(u[:, None] * V, f + 1, rcond=None)[0]
    crr = np.linalg.lstsq(V, rr + np.log(s) / lu(r), rcond=None)[0]
    czz = np.linalg.lstsq(V, Z, rcond=None)[0]
    res = np.abs(u * (V @ cf) - 1 - f).max()
    return Model(cf, al(r), crr, 1 / lu(r), czz), res
mind = {}
for r in RH:
    M, res = fit(r, 31)
    s = np.linspace(1e-9, 1, 200001)
    df = 1 / M.gpos(s)
    mind[r] = [float(df.min()), float(s[np.argmin(df)])]
    print('rho=%.2f  min f\' = %.6f at s=%.4f' % (r, *mind[r]), flush=True)
out['min_df'] = mind
sens = {}
for deg in [27, 31, 35]:
    M, res = fit(28.0, deg)
    P = Colloc3(M, 4096); h = P.density().real
    l = P.integrate(M.logdf, h).real; rb = P.integrate(M.r, h).real
    sens[deg] = [res, l / rb]
    print('deg=%d  fit residual %.2e  Lambda(28)=%.12f' % (deg, res, l / rb), flush=True)
out['deg_sens'] = sens
json.dump(out, open('../splines_results/extras.json', 'w'), indent=1)
print('done')
