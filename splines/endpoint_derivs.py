"""Derivatives of the invariant density of f_L near the endpoint -1 and near the points y_n = f^n(1)
(Theorems A(iv), B(i) and Proposition 2.2), from quintic spline collocation, whose interpolant is of
class C^4.  Floating point; the grid sizes N = 32768 and 65536 are compared."""
import numpy as np, json
from resp3_common import model
from colloc5 import Colloc5
RES = '../splines_results/'
E = json.load(open(RES + 'endpoint.json')); b = E['beta']; kap = E['kappa']
O = json.load(open(RES + 'orbit_speed.json'))['A']
M0 = model('A', 0.0)
t = np.logspace(-4, np.log10(0.5), 300)
tau = np.logspace(-4, -2, 41)
xs = np.linspace(0.80, 1.0, 20001)
out = {'beta': b, 'kappa': kap, 't': t.tolist(), 'tau': tau.tolist(), 'orbit': [[r[0], r[1], r[4]] for r in O[:10]]}
for N in (32768, 65536):
    P = Colloc5(M0, N); w = P.density().real; S = P.spl(w)
    rec = {'mass': float(S.integrate(-1, 1))}
    rec['end'] = [S(-1 + t, j).tolist() for j in range(5)]
    rec['jump4'] = [(S(r[1] - tau, 4) - S(r[1] + tau, 4)).tolist() for r in O[:4]]
    if N == 65536:
        rec['h3_window'] = S(xs, 3).tolist(); rec['h4_window'] = S(xs, 4).tolist(); out['xs'] = xs.tolist()
    out[str(N)] = rec
    print('N=%d mass %.15f' % (N, rec['mass']))
json.dump(out, open(RES + 'endpoint_derivs.json', 'w'))
