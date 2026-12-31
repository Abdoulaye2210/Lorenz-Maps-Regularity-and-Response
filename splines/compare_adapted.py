"""The third parameter derivative of the density of f_L along family (A): cubic and quintic splines on N = 16384 cells
against the mesh adapted to the orbit of 1 (Appendix E.1).  Writes ../splines_results/compare_adapted.json (about one minute)."""
import json, pathlib, sys, numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent/'adapted_mesh')]
from scipy.interpolate import make_interp_spline
from exact_ops import AnColloc
from resp3_common import model
from compute_data import sol, ev

N = 16384; M = sol('A'); g = np.linspace(-1, 1, N + 1); a, b = g[N // 2:-1], g[N // 2 + 1:]; xg, wg = np.polynomial.legendre.leggauss(4)
X = (0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * xg).ravel(); W = (0.5 * (b - a)[:, None] * wg).ravel(); ref = ev(M, 3, 0, X); norm = 2 * float(np.sum(W * np.abs(ref))); out = {'N': N, 'norm': norm}; val = {}
for k in (3, 5):
    P = AnColloc(lambda e: model('A', e), N, k=k); P.setup(r=0.005, M=32); val[k] = np.asarray(P.response(nmax=4)['h'][3]).real
    d = make_interp_spline(g, val[k], k=k)(X) - ref; out['order%d' % k] = dict(L1=2 * float(np.sum(W * np.abs(d))), sup=float(np.abs(d).max()))
out['cubic_quintic_sup'] = float(np.abs(val[3] - val[5]).max())
print(out); json.dump(out, open('../splines_results/compare_adapted.json', 'w'), indent=1)
