"""Checks the points and curves that are plotted in the figures of the paper: python3 check_figures.py          (a few minutes on one core)

make_figures.py is run with its output replaced, so that the plotted coordinates are collected and no file is written.  They are compared with the tables of
the paper and with evaluations that share no code with orbitmesh.py: densities of piecewise linear functions (independent_check.py) and their differences in
the parameter, the inverse of the map near an endpoint in multiple precision, the orbit of 1 and its speeds by their recursions, the batches of the
simulations, and a Runge-Kutta integration of the Lorenz equations.  A difference of order m of a function with step H is the mean of its m-th derivative
with the B-spline of order m as weight; this identity is exact also for derivatives with cusps and is used for h''' and for lambda''''."""
import json, os, pathlib, re, sys
from math import comb, factorial
import numpy as np, mpmath as mp, matplotlib
HERE = pathlib.Path(__file__).resolve().parent; TOP = HERE.parent; os.chdir(HERE); sys.path.insert(0, str(HERE))
import make_figures as MF
from independent_check import N, y, al0, lu, S, dS, L, density, correlations, integral, FAM, at
matplotlib.figure.Figure.savefig = lambda *a, **k: None; MF.legend = lambda *a, **k: None
for q in MF.ALL: q()
REC = {n: [np.asarray(l.get_xydata(), float) for l in g.axes[0].lines] for n, g in MF.done}; BAR = {n: [s for c in g.axes[0].collections for s in c.get_segments()] for n, g in MF.done if g.axes[0].collections}; HIST = {n: g.axes[0].patches[0].get_data() for n, g in MF.done if n == 'model_b'}
MF.plt.close('all'); bad = []; tab = lambda n: re.sub(r'\s+', ' ', open(TOP/'paper'/(n + '.tex')).read()); val = lambda s: float(re.sub(r'\\cdot ?10\^\{(-?\d+)\}', r'e\1', s.replace('$', '')).replace(' ', ''))


def ok(name, c):
    print('ok ' if c else 'BAD', name, flush=True)
    if not c: bad.append(name)


rel = lambda a, b: float(np.max(np.abs(np.asarray(a, float) / np.asarray(b, float) - 1))); trap = np.trapezoid


def spline_mean(x, v, x0, H, m):
    """mean of the plotted function (x, v) over [x0, x0 + mH] with the B-spline of order m as weight"""
    u = np.linspace(0, m, 4001); M = sum((-1) ** i * comb(m, i) * np.maximum(u - i, 0) ** (m - 1) for i in range(m + 1)) / factorial(m - 1); return trap(np.interp(x0 + H * u, x, v) * M, u)


# ---- the map, its inverse near -1, the orbit of 1
beta = 1 / al0 - 1; b3 = beta * (beta - 1) * (beta - 2); b4 = b3 * (beta - 3); G1 = lambda u: S(u) + u * dS(u); f = lambda s: -1 + s ** al0 * S(s ** al0); df = lambda s: al0 * s ** (al0 - 1) * G1(s ** al0)
h0, B0 = density((1.0, al0)); hz = h0[0]; kappa = hz / (al0 * S(np.zeros(1))[0] ** (1 / al0)); f1 = float(f(1.0))
v = {'A': lambda s: -(f(s) + 1), 'B': lambda s: G1(s ** al0) * s ** al0 * np.log(s)}; Y, DY, YD = [1.0], [1.0], {'A': [0.0], 'B': [0.0]}
for n in range(60):
    p, sg = abs(Y[-1]), np.sign(Y[-1]); [YD[q].append(df(p) * YD[q][-1] + sg * v[q](p)) for q in 'AB']; DY.append(DY[-1] * df(p)); Y.append(sg * f(p))
Y, DY = np.array(Y), np.array(DY); YD = {q: np.array(YD[q]) for q in 'AB'}; cn = kappa * DY ** (-1 / al0); Kst = {q: YD[q][30] / DY[30] for q in 'AB'}
mp.mp.dps = 60; CM = [mp.mpf(x) for x in json.load(open(TOP/'model/model.json'))['f_cheb']]; ALM = mp.mpf(8) / 3 / ((mp.sqrt(1201) - 11) / 2)


def Sm(u):
    t = 2 * u - 1; b1 = b2 = mp.mpf(0)
    for c in CM[:0:-1]: b1, b2 = c + 2 * t * b1 - b2, b1
    return CM[0] + t * b1 - b2


def Fm(t):
    """the point s in (0,1] with f(s) = -1 + t"""
    u = mp.findroot(lambda u: u * Sm(u) - t, (t / Sm(mp.mpf(0)) * mp.mpf('0.999'), min(t / Sm(mp.mpf(0)), mp.mpf(1)) * mp.mpf('1.0001'))); return u ** (1 / ALM)


# ---- Figure 10.1
m = REC['model_a']; ok('10.1(a): map, largest difference %.0e' % np.abs(m[1][:, 1] - f(m[1][:, 0])).max(), np.abs(m[1][:, 1] - f(m[1][:, 0])).max() < 1e-13 and np.allclose(m[2], -m[1]))
m = REC['model_b']; e = np.abs(m[0][:, 1] - at(h0, m[0][:, 0])).max(); I = np.r_[0, np.cumsum((h0[1:] + h0[:-1]) / 2) / N]; ed = np.linspace(-1, 1, 51); pb = np.diff(np.sign(ed) * np.interp(np.abs(ed), y, I)) / 0.04; H = HIST['model_b']; d = np.abs(H.values - pb).max()
ok('10.1(b): density, largest difference %.0e; histogram, largest deviation %.1e' % (e, d), e < 1e-9 and round(d, 4) <= 5.0e-3 and np.allclose(H.edges, ed) and abs(H.values.sum() * 0.04 - 1) < 1e-9)

# ---- Figure 10.2: h(-1+t) = h(0) F'(t) for t < 1 - f(1), up to a relative error of 1e-17
a, b = REC['endpoint_a'], REC['endpoint_b']; t = a[1][:, 0]; S0 = Sm(mp.mpf(0)); E = np.zeros(4); KM = 1 / (ALM * S0 ** (1 / ALM)); BM = 1 / ALM - 1
for j in range(5):
    kj = KM * mp.fprod(BM - i for i in range(j)); D = [mp.diff(Fm, mp.mpf(x), j + 1, relative=True) for x in t]; qt = [(D[i] / (kj * mp.mpf(x) ** (BM - j)) - 1) / mp.mpf(x) for i, x in enumerate(t)]; z = mp.mpf('1e-16'); lim = (mp.diff(Fm, z, j + 1, relative=True) / (kj * z ** (BM - j)) - 1) / z
    E = np.maximum(E, [rel(a[2 * j + 1][:, 1], [abs(float(x)) * hz for x in D]), rel(a[2 * j][:, 1], [float(kj) * hz * x ** (beta - j) for x in a[2 * j][:, 0]]), rel(b[2 * j + 1][12:, 1], [float(x) for x in qt[12:]]), rel(b[2 * j][:, 1], [float(lim)] * 2)])
ok('10.2: against the inverse of the map in multiple precision, relative differences %.0e (computed values), %.0e (laws), %.0e (quotients, t > 1e-7), %.0e (limits)' % tuple(E), E[0] < 1e-6 and E[1] < 1e-8 and E[2] < 2e-3 and E[3] < 1e-6)

# ---- Figure 10.3
x, w = REC['orbitsing_a'][0].T; H = 4e-3; k = int(round(H * N)); X = np.arange(int(0.862 * N), int((0.9995 - 3 * H) * N), 1000); D3 = sum((-1) ** (3 - i) * comb(3, i) * h0[X + i * k] for i in range(4)) / H ** 3; e = max(abs(spline_mean(x, w, X[i] / N, H, 3) - D3[i]) for i in range(len(X))); p = REC['orbitsing_a'][1]
ok("10.3(a): h''' against third differences of the density with step 0.004, largest difference %.1e (values up to 37); strokes at y_1, ..., y_8" % e, e < 0.05 and len(p) == 8 and np.abs(p[:, 0] - Y[1:9]).max() < 1e-12 and np.abs(p[:, 1] - np.interp(p[:, 0], x, w)).max() < 0.05)
J = REC['orbitsing_b']; NN = (1, 5, 10, 15, 20); e = max(rel(J[2 * i][:, 1], cn[n] * b4 * J[2 * i][:, 0] ** (beta - 4)) for i, n in enumerate(NN)); r = [J[2 * i + 1][:, 1] / (cn[n] * b4 * J[2 * i + 1][:, 0] ** (beta - 4)) for i, n in enumerate(NN)]; q = J[1][:, 0] < 2.1e-6; e2 = max(np.abs(z[q] - 1).max() for z in r); y1 = -1 + Sm(mp.mpf(1)); J1 = []
Ex = lambda z: mp.diff(Fm, 1 - Fm(1 + z), 1, relative=True) * mp.diff(Fm, 1 + z, 1, relative=True); Rg = lambda z: mp.diff(Fm, 1 - z, 1, relative=True)          # the term of the extra branch below y_1, and the regular part
for tau in J[1][:, 0]: tau = mp.mpf(tau); s_ = tau * mp.mpf(2) ** -30; J1.append(hz * float(mp.diff(Ex, y1 - tau, 4, h=s_) + mp.diff(Rg, y1 - tau, 4, h=s_) - mp.diff(Rg, y1 + tau, 4, h=s_)))
ok("10.3(b): laws, relative difference %.0e; jumps against the laws for tau <= 2e-6, %.1e; jumps at y_1 against the exact formula, %.0e; last ratios %s" % (e, e2, rel(J[1][:, 1], J1), ' '.join('%.2f' % z[-1] for z in r[:4])), e < 1e-6 and e2 < 1.4e-4 and rel(J[1][:, 1], J1) < 1e-5)

# ---- Figure 10.4 and Figure 10.5
V = {q + str(n): REC['derivs_%s%d' % (q, n)][1] * [1, 1e4 if n == 3 else 1] for q in 'AB' for n in (1, 2, 3)}; xd = V['A1'][:, 0]; nrm = lambda z: trap(np.abs(z), xd)
TN = {q: [val(l.split('&')[1 if q == 'A' else 4]) for l in tab('tab_dens').split('\\midrule')[1].split('\\bottomrule')[0].split('\\\\')[:4]] for q in 'AB'}; H4 = np.load(HERE/'data/derivs.npz')
for q in 'AB':
    F = FAM[q]; g = lambda e: density(F(e), h0)[0]; d1, d2, d3 = 2e-5, 2e-4, 1.25e-4; a, b = g(d3), g(-d3); D = [(g(d1) - g(-d1)) / (2 * d1), (g(d2) - 2 * h0 + g(-d2)) / d2 ** 2, (g(2 * d3) - 2 * a + 2 * b - g(-2 * d3)) / (2 * d3 ** 3)]
    e = [nrm(at(D[n - 1], xd) - V[q + str(n)][:, 1]) / TN[q][n - 1] for n in (1, 2, 3)]; e2 = [abs(nrm(V[q + str(n)][:, 1]) / TN[q][n - 1] - 1) for n in (1, 2, 3)]
    ok('10.4, family (%s): distance to differences of the density relative to the norm %.0e, %.0e, %.0e; norms against Table 10.1 %.0e, %.0e, %.0e' % (q, *e, *e2), e[0] < 1e-4 and e[1] < 3e-3 and e[2] < 2e-2 and max(e2) < 2e-3)
    P = REC['taylor_' + q]; e = max(rel(P[3 * n][:, 1], TN[q][n] * P[3 * n][:, 0] ** (n + 1) / factorial(n + 1)) for n in range(4)); r, r4 = [], []; hj = [at(h0, xd)] + [V[q + str(n)][:, 1] for n in (1, 2, 3)] + [H4[q + '4']]
    for ep in (5e-3, 1.25e-3, 3.125e-4):
        for i, sg in ((1, 1), (2, -1)):
            he = at(g(sg * ep), xd)
            for n in range(5):
                he = he - (sg * ep) ** n * hj[n] / factorial(n); j = np.argmin(np.abs(P[3 * n + i][:, 0] - ep)); pv = P[3 * n + i][j, 1]
                if pv > 2e-8: (r if n < 4 else r4).append(nrm(he) / pv - 1)
    ok('10.5, family (%s): lines against Table 10.1, relative difference %.0e; %d norms of remainders computed again, relative differences %.0e (n < 4), %.0e (n = 4)' % (q, e, len(r) + len(r4), np.abs(r).max(), np.abs(r4).max()), e < 1e-5 and np.abs(r).max() < 1e-3 and np.abs(r4).max() < 2e-2)

# ---- Figure 10.6
a = REC['cusps_a']; w, z = a[0].T; pw, pv = a[1].T; q = pw > 0.5; lin = np.polyfit(pw[q], pv[q], 1); c = 1e-4 * b3 * cn[10] * YD['A'][10] ** 3; q = pw < -0.01; e = rel((pv - np.polyval(lin, pw))[q], c * (-1e-3 * pw[q]) ** (beta - 3)); q = np.abs(w) < 0.5; e2 = np.abs(z - np.interp(w, pw, pv))[q].max() / abs(c * 5e-4 ** (beta - 3))
P = REC['cusps_b']; NN = (1, 2, 3, 5, 10); law = [np.abs(b3 * cn[n] * YD['A'][n] ** 3) * (1 - 0.5 * 2 ** (beta - 3)) for n in NN]; e3 = max(rel(P[2 * i][:, 1], law[i] * P[2 * i][:, 0] ** (beta - 3)) for i in range(5)); e4 = [np.abs(P[2 * i + 1][:, 1] / (law[i] * P[2 * i + 1][:, 0] ** (beta - 3)) - 1) for i in range(5)]
ok('10.6: amplitude of the cusp %.0e; curve against prediction for |s - y_10| < 5e-4 %.0e; lines %.0e; increments against the law %.0e (tau < 1e-6), %.0e (all)' % (e, e2, e3, max(z[P[1][:, 0] < 1e-6].max() for z in e4), max(z.max() for z in e4)), e < 1e-5 and e2 < 0.05 and e3 < 1e-6 and max(z[P[1][:, 0] < 1e-6].max() for z in e4) < 0.02)

# ---- Figure 10.7
P = REC['local_a']; ef = lambda s, x: sum((-1) ** i * comb(5, i) * np.where(s * i > x, np.abs(s * i - x) ** beta, 0) for i in range(6)); e = max(np.abs(P[i][:, 1] - ef(s, P[i][:, 0])).max() for i, s in ((0, 1), (1, -1))); r = [np.sqrt(np.mean((P[k][:, 1] - ef(1 - 2 * (k % 2), P[k][:, 0])) ** 2) / np.mean(ef(1 - 2 * (k % 2), P[k][:, 0]) ** 2)) for k in range(2, 10)]
ok('10.7(a): curves %.0e; relative mean square deviations of the points in per cent %s' % (e, ' '.join('%.1f' % (100 * z) for z in r)), e < 1e-9 and max(r[:6]) < 0.006 and max(r) < 0.015)


def dens_map(G, dG, al, h=None):
    """invariant density of the odd map -1 + G(s^al) by piecewise linear functions on the grid y"""
    def inv(t):
        lo, hi = np.zeros_like(t), np.ones_like(t)
        for _ in range(12): m_ = (lo + hi) / 2; q = G(m_) < t; lo, hi = np.where(q, m_, lo), np.where(q, hi, m_)
        u = (lo + hi) / 2
        for _ in range(40):
            du = (G(u) - t) / dG(u); u = np.clip(u - du, u * 1e-3, 1.0)
            if np.abs(du / u).max() < 4e-15: break
        return u
    r = y <= G(1.0) - 1; B = []
    for u, mask in ((inv(np.where(r, 1 + y, 1.0)), r), (inv(np.maximum(1 - y, 1e-300)), y < 1)): x_ = u ** (1 / al); j = np.minimum((x_ * N).astype(int), N - 1); B.append((j, x_ * N - j, np.where(mask, u ** (1 / al - 1) / (al * dG(u)), 0)))
    h = np.where(y < 1, 1 - y, 0.0) if h is None else h
    for _ in range(3000):
        n_ = L(B, h); n_ /= integral(n_); d = np.max(np.abs(n_ - h)); h = n_
        if d < 6e-15: break
    return h


P = REC['local_b']; cs = 1.2954173145326617; hc, D3 = None, {}
for x0 in (-2e-3, 2e-3):
    d = 4e-4; w = {}
    for i in (-2, -1, 1, 2): c = cs + x0 + i * d; hc = dens_map(lambda u: 0.3 * u + c * u ** 5, lambda u: 0.3 + 5 * c * u ** 4, 0.22, hc); w[i] = hc[0]
    D3[x0] = (w[2] - 2 * w[1] + 2 * w[-1] - w[-2]) / (2 * d ** 3)
q = P[2]; z = [q[np.argmin(np.abs(q[:, 0] - 1e3 * x0)), 1] for x0 in D3]; bs = 1 / 0.22 - 1; pr = lambda x: -604.41 + 504.6 * bs * (bs - 1) * (bs - 2) * np.maximum(x, 0) ** (bs - 3); e = np.abs(P[1][:, 1] - pr(1e-3 * P[1][:, 0])).max(); e2 = np.abs(q[:, 1] - pr(1e-3 * q[:, 0])).max()
ok('10.7(b): prediction %.0e; points against the prediction %.1f; values at c_* -+ 0.002: %.2f %.2f, third differences of h_c(0): %.2f %.2f' % (e, e2, *z, *D3.values()), e < 0.05 and e2 < 12 and all(abs(a / b - 1) < 5e-3 for a, b in zip(z, D3.values())))

# ---- Figure 10.8
CS = [('0.3', 0.6, 4, 1.2), ('0.4', 0.6, 3, 1.2), ('0.55', 0.5, 3, 1.3), ('0.65', 0.6, 2, 1.15), ('0.8', 0.9, 2, 0.8), ('0.9', 1.0, 2, 0.7)]; RM = json.load(open(HERE/'data/remainder.json')); TS = [[val(z) for z in l.split('&')] for l in re.findall(r'(0\.\d+ &.*?)\\\\', tab('tab_orders').split('\\midrule')[1])]
for kd, pa, pb, col in (('p', 'orders_a', 'orders_b', 6), ('g', 'orders_c', 'orders_d', 9)):
    A, Q = REC[pa], REC[pb]; e, r, sl = [], [], []
    for i, (al, a, m, c) in enumerate(CS):
        ia = 1 / float(al); K1 = int(np.ceil(ia)); dl, Ev = A[2 * i + 1].T; xx, E_ = A[2 * i].T; X = np.column_stack([np.log(1 / xx), np.ones(100), xx ** (K1 - ia)]); co = np.linalg.lstsq(X, E_ / xx ** ia, rcond=None)[0]; sl.append(co[0] / TS[i][col] - 1)
        q = (Ev / dl ** ia - co[1] - co[2] * dl ** (K1 - ia)) / co[0] + 3 * i; e.append(max(np.abs(q - Q[2 * i + 1][:, 1]).max(), np.abs(np.log(1 / dl) - Q[2 * i + 1][:, 0]).max(), np.abs(Q[2 * i][:, 1] - Q[2 * i][:, 0] - 3 * i).max()))
        if kd == 'p': c = float(RM['runs'][al + 'p']['c_str']); p = float(RM['runs'][al + 'p']['p']); fc = lambda s: -1 + a * s ** float(al) + c * s ** (m * float(al)); assert abs(fc(fc(1.0)) - p) < 1e-13 and abs(fc(p) + p) < 1e-13 and abs(c - TS[i][5]) < 6e-7
        j = np.argmax(dl); d = dl[j]; h = None; tot = 0
        for k in range(K1 + 1): cc = c * (1 + k * d); h = dens_map(lambda u: a * u + cc * u ** m, lambda u: a + m * cc * u ** (m - 1), float(al), h); tot = tot + (-1) ** k * comb(K1, k) * h
        r.append(integral(np.abs(tot)) / Ev[j] - 1)
    ok('10.8 %s: coefficient of the logarithm in the curves against Table 10.3 %.0e; panels consistent to %.0e; E at the largest step computed again, relative differences %s' % ('(a),(b)' if kd == 'p' else '(c),(d)', np.abs(sl).max(), max(e), ' '.join('%+.0e' % z for z in r)), np.abs(sl).max() < 6e-3 and max(e) < 1e-6 and np.abs(r[:5]).max() < 1e-2 and abs(r[5]) < 5e-2)

# ---- Figure 10.9 and Figure E.2: the exponent lambda(eps) from the piecewise linear density
XQ = (np.arange(400000) + 0.5) / 400000; SQ = XQ ** 3; WQ = 3 * XQ ** 2 / 400000 * 2; LS = np.log(SQ); LAM = {}


def lam(q, e):
    if (q, e) not in LAM: fac, al = FAM[q](e); u = SQ ** al; LAM[q, e] = float(np.sum((np.log(fac * al * G1(u)) + (al - 1) * LS) * at(density((fac, al), h0)[0], SQ) * WQ))
    return LAM[q, e]


TD = [[val(z) for z in (l.split('&')[1], l.split('&')[4])] for l in re.findall(r'(\d & \$[^\\]*?.*?)\\\\', tab('tab_derivs').split('family (A)}}')[1])]; TL = {'A': [z[0] for z in TD[:4]], 'B': [z[0] for z in TD[4:8]]}; d = 2.5e-4
for i, q in enumerate('AB'):
    e, z = REC['lamfour_a'][i].T; g = [round(-2.5e-3 + d * j, 12) for j in range(21)]; w = np.array([lam(q, s) for s in g]); D4 = np.array([sum((-1) ** k * comb(4, k) * w[j + k] for k in range(5)) for j in range(17)]) / d ** 4; M = np.array([1e6 * spline_mean(1e-3 * e, z, g[j], d, 4) for j in range(17)])
    ok("10.9, family (%s): lambda'''' against fourth differences of lambda with step 2.5e-4 at 17 points, relative difference at most %.0e; value at 0 against Table 10.2 %.0e" % (q, rel(D4, M), abs(1e6 * REC['lamfour_a'][2][i + 1, 1] / TL[q][3] - 1)), rel(D4, M) < 2e-2 and abs(1e6 * REC['lamfour_a'][2][i + 1, 1] / TL[q][3] - 1) < 3e-5)
b = REC['lamfour_b']; a = REC['lamfour_a'][0]; ok('10.9(b): part of the curve of 10.9(a)', np.abs(np.interp(b[0][:, 0] / 10, a[:, 0], a[:, 1]) - b[0][:, 1]).max() < 1e-9 and b[0][0, 0] == -2 and b[0][-1, 0] == 2 and len(b[0]) >= 321)
P = REC['steps_a']; r = []
for i, q in enumerate('AB'):
    for dl in P[2 + i][:2, 0]: s = 2.5e-5; lp = lambda e: (lam(q, e + s) - lam(q, e - s)) / (2 * s); r.append(abs((lp(dl) - 2 * lp(0.0) + lp(-dl)) / dl ** 2 - TL[q][2]) / P[2 + i][np.argmin(np.abs(P[2 + i][:, 0] - dl)), 1] - 1)
wA, wB = (kappa * abs(Kst[q]) ** (1 / al0) for q in 'AB'); e = max(rel(P[0][:, 1], wA * P[0][:, 0] ** (1 / al0 - 3)), rel(P[1][:, 1], 8.2784e6 * P[1][:, 0] ** 2 + wB * P[1][:, 0] ** (1 / al0 - 3)))
ok('E.2(a): errors for the two largest steps computed again, relative differences %s; coefficients %.3g and %.2g; lines %.0e' % (' '.join('%+.0e' % z for z in r), wA, wB, e), np.abs(r).max() < 2e-2 and e < 1e-4 and '%.3g' % wA == '1.76e+06')
P = REC['steps_b']; cnt = []; res = 0
for i, q in enumerate('AB'):
    def it(e, n): fac, al = FAM[q](np.asarray(e, float)); z = np.ones_like(e); [z := np.sign(z) * (-1 + fac * np.abs(z) ** al * S(np.abs(z) ** al)) for _ in range(n)]; return z
    e, nn = 1e-3 * P[i][:, 0], np.round(P[i][:, 1]).astype(int); res = max(res, max(abs(float(it(s, n)) / ((float(it(s + 1e-9, n - 1)) - float(it(s - 1e-9, n - 1))) / 2e-9 * df(abs(float(it(s, n - 1)))))) for s, n in zip(e, nn)))
    g = np.linspace(-2.5e-3, 2.5e-3, 700003); fac, al = FAM[q](g); z = np.ones_like(g); k = 0
    for n in range(1, 28): z = np.sign(z) * (-1 + fac * np.abs(z) ** al * S(np.abs(z) ** al)); k += np.sum((z[1:] * z[:-1] < 0) & (np.abs(z[1:] - z[:-1]) < 0.5))
    cnt.append((len(e), int(k)))
ok('E.2(b): f_eps^n(1) = 0 at the plotted parameters to %.0e; numbers of parameters plotted and found again %s' % (res, cnt), res < 1e-8 and cnt == [(71, 71), (13, 13)])

# ---- Figure 10.10
from scipy.sparse.linalg import eigs, LinearOperator
ev = np.sort(np.abs(eigs(LinearOperator((N + 1, N + 1), matvec=lambda z: L(B0, np.ravel(z)), dtype=float), k=4, ncv=40, tol=1e-9, v0=h0 * (1 + y), return_eigenvectors=False)))[::-1]; r = ev[1]; c0 = correlations(h0, B0, 60); a, b = REC['corr_a'], REC['corr_b']; e = [np.abs(np.abs(c0) - a[1][:, 1]).max(), rel(a[0][:, 1], 0.016 * r ** a[0][:, 0])]; d = 1e-5
for i, (q, c) in enumerate((('A', 0.58), ('B', 0.26))): dc = (correlations(*density(FAM[q](d), h0), 60) - correlations(*density(FAM[q](-d), h0), 60)) / (2 * d); e += [np.abs(np.abs(dc) - b[2 * i + 1][:, 1]).max(), rel(b[2 * i][:, 1], c * (b[2 * i][:, 0] + 1) * r ** b[2 * i][:, 0])]
u = all((p[1][:, 1] <= np.interp(p[1][:, 0], p[0][:, 0], p[0][:, 1]) * 1.001).all() for p in (a, b[:2], b[2:])); ok('10.10: C_n %.0e; derivatives %.0e (A), %.0e (B); second eigenvalue of modulus %.5f, lines %.0e; the computed values lie below the bounds' % (e[0], e[2], e[4], r, max(e[1], e[3], e[5])), e[0] < 1e-10 and e[2] < 1e-6 and e[4] < 1e-6 and max(e[1], e[3], e[5]) < 1e-3 and u)

# ---- Figure 10.11: averages of the maps fitted again to the data at five Rayleigh numbers, tables, batches of the simulations
TR = [[val(z.split('\\pm')[0]) for z in l.split('&')] for l in re.findall(r'(\$2[78][.\d]*\$ & .*?)\\\\', tab('tab_rho'))]; TT = [val(z) for z in tab('tab_rhoderiv').split('formula, interpolated family &')[1].split('\\\\')[0].split('&')]; RH = np.array([z[0] for z in TR]); ch = np.polynomial.chebyshev; mod = []
for rh in RH:
    Q = np.loadtxt(TOP/'data/quotient'/('q%s_%g.txt' % ('8' if rh in (27.5, 28.5) else '', rh))); l_ = (-11 + np.sqrt(81 + 40 * rh)) / 2; al = 8 / 3 / l_; u = Q[:, 0] ** al; Vm = ch.chebvander(2 * u - 1, 31)
    cF = np.linalg.lstsq(Vm * u[:, None], Q[:, 1] + 1, rcond=None)[0]; cR = np.linalg.lstsq(Vm, Q[:, 2] + np.log(Q[:, 0]) / l_, rcond=None)[0]; cZ = np.linalg.lstsq(Vm, Q[:, 3], rcond=None)[0]; Sf = lambda u: ch.chebval(2 * u - 1, cF); dG = lambda u: Sf(u) + 2 * u * ch.chebval(2 * u - 1, ch.chebder(cF))
    h = at(dens_map(lambda u: u * Sf(u), dG, al, h0), SQ); us = SQ ** al; rb = np.sum((ch.chebval(2 * us - 1, cR) - LS / l_) * h * WQ); mod.append((np.sum((np.log(al * dG(us)) + (al - 1) * LS) * h * WQ) / rb, np.sum(ch.chebval(2 * us - 1, cZ) * h * WQ) / rb))
mod = np.array(mod); X = RH - 28; SM = [np.load(TOP/'data/simulation_taylor'/('sim_%g.npy' % r)) for r in RH]; mu = np.array([z.mean(0) for z in SM]); se = np.array([z.std(0, ddof=1) / len(z) ** 0.5 for z in SM])
for k, (pa, pc, sc, s2, i, j) in enumerate((('rho_a', 'rho_c', 1e4, 1e5, 1, 0), ('rho_b', 'rho_d', 1e3, 1e5, 4, 2))):
    P = REC[pa]; base = mod[2, k] + TT[j] * X; sg = np.array([z[:, 1] for z in BAR[pa]]); e = [np.abs(np.interp(X, *P[0].T) - sc * (mod[:, k] - base)).max(), np.abs(P[2][:, 1] - sc * (mu[:, k] - base)).max(), np.abs(P[1][:, 1] - sc * 0.5 * TT[j + 1] * P[1][:, 0] ** 2).max(), rel((sg[:, 1] - sg[:, 0]) / 2, sc * se[:, k]), np.abs(mod[:, k] - [z[i] for z in TR]).max()]
    P = REC[pc][1]; sg = np.array([z[:, 1] for z in BAR[pc]]); e2 = [np.abs(P[:, 1] - s2 * (mu[:, k] - mod[:, k])).max(), np.abs(sg.mean(1) - P[:, 1]).max(), rel((sg[:, 1] - sg[:, 0]) / 2, s2 * se[:, k])]
    ok('10.11 %s: curve through the models, fitted and averaged again %.0e, simulations %.0e, second-order term %.0e (units of the axis), error bars %.0e; Table 10.5 %.0e; differences and standard errors %.0e %.0e' % ('(a),(c)' if k == 0 else '(b),(d)', *e, e2[0], e2[2]), max(e[:2]) < 0.02 and e[2] < 1e-3 and e[3] < 1e-9 and e[4] < (6e-7 if k == 0 else 6e-6) and e2[0] < 0.1 and e2[1] < 1e-9 and e2[2] < 1e-9)

# ---- Figure E.1: the density near -1 from the values of h on [-0.9, 0.9]
F_ = lambda t: float(Fm(mp.mpf(t))); dF = lambda t: 1 / df(F_(t))


def hval(t):
    """h(-1 + t), by evenness also h(1 - t)"""
    if t > 0.1: return float(at(h0, 1 - t))
    o = hz * dF(t)
    if t > 1 - f1: o += hval(1 - F_(2 - t)) * dF(2 - t)
    return o


P = REC['branches']; dev = lambda t, h: h / (kappa * t ** beta) - 1; t0, t2 = 1 - f1, 1 - Y[2]; x, z = P[5].T; e = np.abs(z - [dev(t, hval(t)) for t in x]).max(); q = P[3][::20]; e2 = np.abs(q[:, 1] - [dev(t, hval(t)) for t in q[:, 0]]).max(); q = P[4][::40]; e3 = np.abs(q[:, 1] - [dev(t, hz * dF(t)) for t in q[:, 0]]).max()
ok('E.1: computed values %.0e, exact formula %.0e, first term %.0e, t_0 = %.6f, t_2 = %.6f' % (e, e2, e3, t0, t2), max(e, e2, e3) < 1e-7 and abs(P[0][0, 0] - t0) < 1e-12 and abs(P[1][0, 0] - t2) < 1e-12 and rel(P[2][:, 1], 6.96848 * P[2][:, 0]) < 1e-5 and P[3][-1, 0] < t2 < P[5][P[5][:, 0] > t2, 0].min())

# ---- Figures F.1 and F.2
rhs = lambda u: np.array([10 * (u[1] - u[0]), 28 * u[0] - u[1] - u[0] * u[2], u[0] * u[1] - 8 / 3 * u[2]])
def step(u, h): k1 = rhs(u); k2 = rhs(u + h / 2 * k1); k3 = rhs(u + h / 2 * k2); k4 = rhs(u + h * k3); return u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
def crossing(u, h=1e-3):
    v_ = step(u, h)
    while True:
        w_ = step(v_, h)
        if v_[2] > 27 >= w_[2]:
            lo, hi = 0., h
            for _ in range(50): m_ = (lo + hi) / 2; lo, hi = (m_, hi) if step(v_, m_)[2] > 27 else (lo, m_)
            return step(v_, hi)
        v_ = w_
P = REC['section']; c = P[0]; e = max(np.abs(crossing(np.r_[c[i], 27.])[:2] - c[i + 1]).max() for i in (0, 777, 5000, 12345, 19990)); l_, Vv = np.linalg.eig(np.array([[-10, 10, 0], [28, -1, 0], [0, 0, -8 / 3]])); u = np.real(Vv[:, np.argmax(np.real(l_))]); Ep = crossing(1e-7 * u * np.sign(u[0]))[:2]; e2 = np.abs(np.abs(P[-1][0]) - np.abs(Ep)).max(); con = 0
for i in range(1, 12):                          # two points of one leaf, followed over two returns
    if i in (1, 6, 11): continue                # the leaves through the ends of T and through (0,0)
    a, b = (np.r_[P[i][int(q * len(P[i]))], 27.] for q in (0.35, 0.65)); d = np.abs(a - b).max(); con = max(con, np.abs(crossing(crossing(a)) - crossing(crossing(b))).max() / d)
s = np.linspace(-1, 1, 11); mid = max(np.min(np.hypot(*(P[1 + i] - s[i] * P[-1][np.argmax(P[-1][:, 0])]).T)) for i in range(11)); ok('F.1: consecutive crossings %.0e; E = (%.5f, %.5f), %.0e; distance of two points of a leaf after two returns / before %.0e; leaves pass within %.0e of their points of T' % (e, *Ep, e2, con, mid), e < 1e-5 and e2 < 2e-5 and con < 1e-3 and mid < 0.06)
Q, O = np.loadtxt(TOP/'data/quotient/q_28.txt'), np.loadtxt(TOP/'data/quotient/test_points_28.txt'); mo = json.load(open(TOP/'model/model.json')); cR, cZ = (np.array([float(z) for z in mo[k + '_cheb']]) for k in 'rZ'); rL = lambda s: -np.log(s) / lu + ch.chebval(2 * s ** al0 - 1, cR); ZL = lambda s: ch.chebval(2 * s ** al0 - 1, cZ); P = REC['fit_a']
p = P[2][np.isfinite(P[2][:, 1])]; j = [int(np.argmin(np.abs(p[:, 0] - z))) for z in O[:, 0]]          # the line through the 400 other points is interrupted
ok('F.2(a): %d and %d deviations, largest %.2f' % (len(P[1]), len(set(j)), np.abs(P[1][:, 1]).max()), len(P[1]) == 1401 and len(set(j)) == 400 and np.array_equal(p[j, 0], O[:, 0]) and np.abs(P[1][:, 1] - 1e7 * (f(Q[:, 0]) - Q[:, 1])).max() < 1e-6 and np.abs(p[j, 1] - 1e7 * (f(O[:, 0]) - O[:, 1])).max() < 1e-6)
for nm, F, k in (('fit_b', rL, 2), ('fit_c', ZL, 3)):
    P = REC[nm]; j = [int(np.argmin(np.abs(Q[:, 0] - z))) for z in P[1][:, 0]]; ok('F.2(%s): curve %.0e; %d computed values, distance from the curve %.0e' % (nm[-1], np.abs(P[0][:, 1] - F(P[0][:, 0])).max(), len(j), np.abs(P[1][:, 1] - F(P[1][:, 0])).max()), np.abs(P[0][:, 1] - F(P[0][:, 0])).max() < 1e-12 and len(set(j)) == 1401 and np.allclose(Q[j, k], P[1][:, 1], rtol=1e-14) and np.abs(P[1][:, 1] - F(P[1][:, 0])).max() < 6e-6)
print('BAD:', len(bad))
