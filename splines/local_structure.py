"""The local structure of the density in the parameter and in space, Theorem D(iii):
   h_eps(x+s) = P_x(eps,s) + sum_{y_n=x} c_n (dy_n eps - s)_+^beta + sum_{y_n^-=x} c_n^- (s - dy_n^- eps)_+^beta + o((|eps|+|s|)^beta),
with P_x a polynomial of degree at most k-1 (Section 10.4, Figure 10.6).  A difference of order K >= k in eps removes P_x.
(1) f_L along family (A), K = 5, at y_n = f_L^n(1), n = 1, 2, 3, 5, 8, 12: for eps = -+ delta,
       D(xi) = sum_i (-1)^i binom(K,i) h_{i eps}(y_n + |dy_n| delta xi) / (c_n (|dy_n| delta)^beta)
    should tend to e_+-(xi) = sum_i (-1)^i binom(K,i) (+-i - xi)_+^beta, where +- is the sign of dy_n eps.
(2) f_c (special_map.py) at the parameter c* with f_{c*}^2(1) = 0, K = 4, at x = 0, where the orbits of 1 and of -1 both
    arrive: the fourth differences of c -> h_c(0).
Densities: cubic spline collocation; values off the nodes by one step of the transfer operator.  Floating point.
Usage: python local_structure.py [N]"""
import numpy as np, json, sys, time
from math import comb
from resp3_common import model as modelL
from lorenzmap2 import Colloc3, apply_L
from scipy.interpolate import CubicSpline
import special_map as SP

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
yy = np.linspace(-1, 1, N + 1)


def coeffs(K): return [(-1) ** i * comb(K, i) for i in range(K + 1)]


def dens(M):
    S = CubicSpline(yy, Colloc3(M, N).density().real)
    return lambda x: apply_L(M, S, x)


def profile(K, beta, xi, side):
    """sum_i (-1)^i binom(K,i) (side*i - xi)_+^beta"""
    return sum(q * np.maximum(side * i - xi, 0.0) ** beta for i, q in enumerate(coeffs(K)))


out = {'N': N}
# ---- (1) f_L along family (A) ----------------------------------------------------------------------------------
K = 5; sgn = coeffs(K); t0 = time.time()
beta = json.load(open('../splines_results/endpoint.json'))['beta']; O = json.load(open('../splines_results/orbit_speed.json'))['A']
ns = [1, 2, 3, 5, 8, 12]; XI = np.linspace(-6, 6, 241); DEL = [float(v) for v in 1e-3 * 2.0 ** (-np.arange(0, 7) / 1.0)]
H0 = dens(modelL('A', 0.0)); rec = {}; C5 = float(profile(K, beta, np.array([0.0]), 1)[0])
for d in DEL:
    for side in (1, -1):                       # side = sign(dy_n eps); dy_n < 0 along (A), so eps = -side*delta
        H = [H0] + [dens(modelL('A', -side * i * d)) for i in range(1, K + 1)]
        for n in ns:
            _, x, yd, _, c = O[n - 1][:5]
            X = x + abs(yd) * d * XI
            rec['%d_%g_%d' % (n, d, side)] = (sum(sgn[i] * H[i](X) for i in range(K + 1)) / (c * (abs(yd) * d) ** beta)).tolist()
    print('delta=%.3g  D(0)/e_+(0) for n=%s: %s ; other side: %s   %.0fs' % (d, ns,
          ' '.join('%.3f' % (np.interp(0, XI, rec['%d_%g_1' % (n, d)]) / C5) for n in ns),
          ' '.join('%+.3f' % (np.interp(0, XI, rec['%d_%g_-1' % (n, d)]) / C5) for n in ns), time.time() - t0), flush=True)
out['fL'] = {'K': K, 'beta': beta, 'n': ns, 'delta': DEL, 'xi': XI.tolist(), 'D': rec,
             'pred_active': profile(K, beta, XI, 1).tolist(), 'pred_other': profile(K, beta, XI, -1).tolist()}
json.dump(out, open('../splines_results/local_structure.json', 'w'))

# ---- (2) the special parameter ---------------------------------------------------------------------------------
K = 4; sgn = coeffs(K); t0 = time.time(); cs, al, b2 = SP.cs, SP.al, SP.beta
h0 = Colloc3(SP.model(cs), N).density().real; mid = N // 2
dfn = float(np.prod([SP.fp(v, cs) for v in SP.orbit(cs, 1)])); yd = SP.ydot(cs, 2)
kap = h0[mid] / (al * SP.a ** (1 / al)); A = 2 * kap * abs(yd) ** b2 / dfn ** (1 / al)
C2 = float(profile(K, b2, np.array([0.0]), 1)[0])
DS = [float(v) for v in np.logspace(-2.7, -4.1, 12)]; res = {'right': [], 'left': []}
for d in DS:
    for nm, sg in (('right', 1), ('left', -1)):
        v = h0[mid] + sum(sgn[i] * Colloc3(SP.model(cs + sg * i * d), N).density().real[mid] for i in range(1, K + 1))
        res[nm].append(float(v))
    print('special: delta=%.3g  fourth difference/prediction: right %.4f, left %+.4f' % (d, res['right'][-1] / (C2 * A * d ** b2), res['left'][-1] / (C2 * A * d ** b2)), flush=True)
out['special'] = {'K': K, 'cstar': cs, 'alpha': al, 'beta': b2, 'h0': float(h0[mid]), 'kappa': float(kap), 'dfn': dfn, 'ydot': yd, 'amp': float(A),
                  'C_beta': C2, 'delta': DS, 'right': res['right'], 'left': res['left']}
json.dump(out, open('../splines_results/local_structure.json', 'w'))
print('done %.0fs' % (time.time() - t0))
