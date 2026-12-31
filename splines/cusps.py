"""Cusps of h^[3] along family (A) at the points y_n = f^n(1): the third eps-derivative of the term
c_n (y_n - y)_+^beta of Proposition 2.2 is beta(beta-1)(beta-2) c_n (dy_n/deps)^3 (y_n - y)_+^(beta-3).
Compares the antisymmetric increment of h^[3] around y_n with this prediction, for h^[3] computed with
exact parameter derivatives of the discretised operator (exact_ops.py) on grids of N cells.
Floating point.  Usage: python cusps.py [N ...]"""
import numpy as np, json, sys, os
from scipy.interpolate import make_interp_spline
from resp3_common import model
from exact_ops import AnColloc
RES = '../splines_results/'
NS = [int(x) for x in sys.argv[1:]] or [8192, 32768]
E = json.load(open(RES + 'endpoint.json')); b = E['beta']
O = json.load(open(RES + 'orbit_speed.json'))['A']
b3 = b * (b - 1) * (b - 2)
tau = np.logspace(-3.5, np.log10(6e-3), 26)
out = {'beta': b, 'tau': tau.tolist(), 'n': [5, 10, 15, 20], 'N': NS, 'data': {}, 'pred': [], 'coef': []}
for n in out['n']:
    C = b3 * O[n - 1][4] * O[n - 1][2] ** 3
    out['coef'].append(C); out['pred'].append((C * (tau ** (b - 3) - (2 * tau) ** (b - 3) / 2)).tolist())
for N in NS:
    P = AnColloc(lambda e: model('A', e), N, k=3); P.setup(r=0.005, M=32)
    h3 = P.response(nmax=3)['h'][3]; y = np.linspace(-1, 1, N + 1); S = make_interp_spline(y, h3, k=3)
    rows = []
    for j, n in enumerate(out['n']):
        yn = O[n - 1][1]
        D = (S(yn - tau) - S(yn + tau)) - (S(yn - 2 * tau) - S(yn + 2 * tau)) / 2
        rows.append(D.tolist()); r = D / np.array(out['pred'][j])
        print('N=%d n=%2d coefficient %.4g  ratio to prediction at tau = 3.2e-4, 5e-4, 1e-3, 2e-3, 4e-3: %s' % (N, n, out['coef'][j],
              ' '.join('%.3f' % np.interp(np.log10(x), np.log10(tau), r) for x in (3.2e-4, 5e-4, 1e-3, 2e-3, 4e-3))), flush=True)
    out['data'][str(N)] = rows
    if N == NS[-1]:
        yn = O[4][1]; xs = np.linspace(yn - 0.006, yn + 0.006, 1201)
        out['zoom'] = {'n': 5, 'yn': yn, 'x': xs.tolist(), 'h3': S(xs).tolist(), 'coef': out['coef'][0]}
json.dump(out, open(RES + 'cusps.json', 'w'))
