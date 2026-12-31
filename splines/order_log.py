"""The remainder in L^1 for exponents alpha on both sides of 1/2 (Theorem D(i),(iv),(v)); driver of order_log.c.
Odd Lorenz maps f(s) = -1 + G(s^alpha), G(u) = a u + c u^m, along the family c(1 + eps), which moves f(1);
   E(delta) = || sum_{i=0}^{k+1} (-1)^i binom(k+1,i) h_{i delta} ||_{L^1},   k = k_alpha.
Theorem D gives E(delta) = O(delta^(1/alpha) log(1/delta)).  If the singular terms at the points y_n, moving with
the speeds dy_n, act independently, then E(delta)/delta^(1/alpha) grows like S log(1/delta) with
   S = 2 kappa |K|^(1/alpha) J / lam1,   J = int | sum_i (-1)^i binom(k+1,i) (i - xi)_+^beta | dxi,
K = lim dy_n/(f^n)'(1), lam1 the mean of log f' along the orbit of 1; the factor 2 counts both endpoints.
Nothing is fitted in S.  Floating point (long double).   Usage: python order_log.py [alpha ...]
Needs the program order_log_c:  gcc -O3 -march=native -o order_log_c order_log.c -lm"""
import numpy as np, json, subprocess, time
from math import comb, ceil, log
from scipy.integrate import quad

CASES = [(0.30, 0.6, 1.2, 4), (0.40, 0.6, 1.2, 3), (0.55, 0.5, 1.3, 3), (0.65, 0.6, 1.15, 2), (0.80, 0.9, 0.8, 2), (0.90, 1.0, 0.7, 2)]
NS = {0.30: [2 ** 16, 2 ** 17], 0.40: [2 ** 17, 2 ** 18]}; D0 = 0.016; NJ = {0.30: 10, 0.40: 12}   # defaults: N = 2^18, 2^20 and 14 steps
import sys, os
if len(sys.argv) > 1: CASES = [t for t in CASES if '%.2f' % t[0] in sys.argv[1:]]


def G1(u, a, c, m): return a + m * c * u ** (m - 1)


def orbit_data(al, a, c, m, nmax):
    """n, y_n, (f^n)'(1), dy_n/deps for the family c(1+eps)"""
    y, df, yd, L = 1.0, 1.0, 0.0, []
    for n in range(1, nmax + 1):
        u = abs(y) ** al; fp = al * abs(y) ** (al - 1) * G1(u, a, c, m); v = np.sign(y) * c * u ** m
        yd = fp * yd + v; df *= fp; y = np.sign(y) * (-1 + a * u + c * u ** m); L.append((n, y, df, yd))
    return L


def Jconst(beta, m):
    f = lambda x: abs(sum((-1) ** i * comb(m, i) * max(i - x, 0.0) ** beta for i in range(m + 1)))
    tot = sum(quad(f, j, j + 1, limit=400, epsabs=1e-12)[0] for j in range(-1, m)) + sum(quad(f, -2.0 ** (q + 1), -2.0 ** q, limit=400)[0] for q in range(0, 6))
    lead = abs(np.prod([beta - j for j in range(m)]))                        # f(x) ~ lead |x|^(beta-m), x -> -infinity
    return tot + lead * 64.0 ** (beta - m + 1) / (m - 1 - beta)


out = json.load(open('../splines_results/order_log.json')) if os.path.exists('../splines_results/order_log.json') else {'cases': {}}
for al, a, c, m in CASES:
    k = ceil(1 / al - 1e-12) - 1; ia = 1 / al; beta = ia - 1
    sg = np.linspace(1e-6, 1, 200001); fmin = float((al * sg ** (al - 1) * G1(sg ** al, a, c, m)).min())
    O = orbit_data(al, a, c, m, 40); rec = {'a': a, 'c': c, 'm': m, 'k': k, 'fmin': fmin, 'E': {}, 'orbit': [[int(q[0])] + [float(v) for v in q[1:]] for q in O]}
    for N in NS.get(al, [2 ** 18, 2 ** 20]):
        t0 = time.time()
        r = subprocess.run(['./order_log_c', repr(al), repr(a), repr(c), str(m), str(k), str(N), repr(D0), str(NJ.get(al, 14))], capture_output=True, text=True).stdout.split('\n')
        h0 = [float(l.split()[1]) for l in r if l.startswith('h0')][0]; T = [[float(v) for v in l.split()[1:]] for l in r if l and not l.startswith('h0')]
        dl = np.array([t[0] for t in T]); E = np.array([t[1] for t in T]); rec['E'][str(N)] = E.tolist(); rec['deltas'] = dl.tolist(); rec['h0'] = h0
        kap = h0 / (al * a ** ia); Kst = O[-1][3] / O[-1][2]; nm = max(1, sum(1 for q in O if abs(q[3]) * dl[-1] < 1)); lam1 = log(O[nm - 1][2]) / nm
        J = Jconst(beta, k + 1); S = 2 * kap * abs(Kst) ** ia * J / lam1
        rec.update(kappa=kap, K=Kst, lam1=lam1, J=J, S=S, nmax=nm)
        q = E / dl ** ia; L = np.log(1 / dl); fit = np.polyfit(L[4:], q[4:], 1); rec['fit_%d' % N] = [float(x) for x in fit]
        sl = np.log2(E[:-1] / E[1:]); rec['slopes_%d' % N] = sl.tolist()
        print('alpha=%.2f k=%d 1/alpha=%.3f min f\'=%.2f N=%d | E/delta^(1/alpha): %s | slopes %s | S pred %.3g fitted %.3g (lam1 %.3f, K %.3f, J %.3f)  %.0fs' % (al, k, ia, fmin, N,
              ' '.join('%.3g' % x for x in q), ' '.join('%.2f' % s for s in sl), S, fit[0], lam1, Kst, J, time.time() - t0), flush=True)
    if os.path.exists('../splines_results/order_log.json'): out = json.load(open('../splines_results/order_log.json'))      # several cases may run in parallel
    out['cases']['%.2f' % al] = rec
    json.dump(out, open('../splines_results/order_log.json', 'w'), indent=1)
print('done')
