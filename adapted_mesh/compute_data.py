"""Computes the data behind the figures and tables of Section 10 and Appendix E with the solver of orbitmesh.py.

usage: python compute_data.py [part ...]        without arguments all parts except lamfour, flow are computed

parts: base taylor local special steps branches quotients checks corr alpha remainder rho fit hist lamfour convergence
The results are written to data/.  Everything is floating point arithmetic."""
import sys, json, time, math, pathlib, subprocess, warnings
import numpy as np
from math import factorial, comb
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from flmodel import *
warnings.filterwarnings('ignore'); ROOT = HERE.parent; DATA = HERE/'data'; DATA.mkdir(exist_ok=True); T0 = time.time()
beta = float(BETA); ia = beta + 1; b3 = beta * (beta - 1) * (beta - 2); b4 = b3 * (beta - 3); FAM = {'A': famA, 'B': famB}
say = lambda *a: print('%6.0f s  ' % (time.time() - T0), *a, flush=True)
_sol = {}


def sol(f):
    """the density of f_L with all derivatives of total order at most four, families (A) and (B)"""
    if f not in _sol: M = OrbitMesh(FAM[f](), D=4, P=10); M.solve(); _sol[f] = M
    return _sol[f]


def ev(M, n, j, x):
    """d_eps^n d_y^j h at points x of either sign (h is even)"""
    x = np.asarray(x, dtype=LD); return np.where(x < 0, (-1.0) ** j, 1.0) * factorial(n) * factorial(j) * M.evaluate(M.H[M.T.ix[(n, j)]], np.abs(x))


def dens(F, **kw): M = OrbitMesh(F, D=0, **{'P': 10, **kw}); M.solve(); return M


class Orb:
    """orbit of 1 under f_L: points, derivatives of the iterates, speeds along (A) and (B), amplitudes"""
    def __init__(s):
        A, B = sol('A'), sol('B'); s.y = np.array([q[1] for q in A.orbit[:31]]); s.df = np.array([float(q[2]) for q in A.orbit[:31]]); s.vA = np.array([float(q[3]) for q in A.orbit[:31]]); s.vB = np.array([float(q[3]) for q in B.orbit[:31]])
        s.h0 = float(A.evaluate(A.H[0], [0.0])[0]); s.kappa = s.h0 / float(AL * A.F.G1(LD(0)) ** (1 / AL)); s.c = s.kappa * s.df ** (-ia); s.KA, s.KB = s.vA[-1] / s.df[-1], s.vB[-1] / s.df[-1]


def base():
    """map, density, endpoint law, jumps of h'''' at the orbit of 1, parameter derivatives, cusps of h^[3], norms, averages"""
    A, B = sol('A'), sol('B'); o = Orb(); y = o.y
    np.savez(DATA/'orbit.npz', y=y.astype(float), df=o.df, ydotA=o.vA, ydotB=o.vB, c=o.c, kappa=o.kappa, beta=beta, h0=o.h0)
    s = np.concatenate([np.geomspace(1e-14, 1e-3, 200), np.linspace(1e-3, 1, 500)[1:]]); x = np.linspace(-1, 1, 801)[1:-1]; np.savez(DATA/'model.npz', s=s, f=np.asarray(A.F.f(s.astype(LD)), float), x=x, h=ev(A, 0, 0, x))
    kj = [o.kappa]; gam = -(1 + beta / 2) * 2 * float(A.F.taylor(LD(0), 2)[0]) / float(A.F.G1(LD(0))) ** 2
    for j in range(1, 5): kj.append(kj[-1] * (beta - j + 1))
    gj = [gam * (beta + 1) / (beta + 1 - j) for j in range(5)]; t = np.geomspace(1e-8, 0.0124, 61).astype(LD)
    np.savez(DATA/'endpoint.npz', t=t.astype(float), d=np.array([(-1.0) ** j * ev(A, 0, j, 1 - t) for j in range(5)]), kj=kj, gj=gj, beta=beta)
    xs = np.unique(np.concatenate([np.linspace(0.86, 1, 700)] + [float(y[n]) - np.geomspace(1e-9, 6e-3, 40) for n in range(1, 10)] + [float(y[n]) + np.geomspace(1e-9, 6e-3, 10) for n in range(1, 10)])); xs = xs[(xs > 0.86) & (xs < 1)]
    tau = np.geomspace(1e-8, 1e-3, 53); tl = tau.astype(LD); JN = [1, 5, 10, 15, 20]
    np.savez(DATA/'orbitsing.npz', x=xs, h3=ev(A, 0, 3, xs), y3=ev(A, 0, 3, y[1:10]), tau=tau, n=JN, J=np.array([ev(A, 0, 4, y[n] - tl) - ev(A, 0, 4, y[n] + tl) for n in JN]))
    xd = np.unique(np.concatenate([np.linspace(0, 1, 1200)] + [abs(float(y[n])) + sg * np.geomspace(1e-7, 3e-3, 14) for n in range(1, 27) for sg in (1, -1)])); xd = xd[(xd > 0) & (xd < 1)]; xx = np.concatenate([-xd[::-1], xd])
    np.savez(DATA/'derivs.npz', x=xx, **{'%s%d' % (f, n): ev(M, n, 0, xx) for f, M in (('A', A), ('B', B)) for n in range(1, 5)})
    CN = [1, 2, 3, 5, 10]; g = lambda n, t: ev(A, 3, 0, y[n] - t) - ev(A, 3, 0, y[n] + t); n0 = 10; w = np.unique(np.concatenate([np.linspace(-6e-3, 6e-3, 401), -np.geomspace(1e-9, 6e-3, 60)])).astype(LD)
    np.savez(DATA/'cusps.npz', n0=n0, w=w.astype(float), v=ev(A, 3, 0, y[n0] + w), tau=tau, n=CN, D=np.array([g(n, tl) - 0.5 * g(n, 2 * tl) for n in CN]))
    a, b = averages(A, [crL], [czL]), averages(B, [crL], [czL]); np.savez(DATA/'norms.npz', A=[L1norm(A, A.deriv(n)) for n in range(1, 5)], B=[L1norm(B, B.deriv(n)) for n in range(1, 5)], H=[L1norm(A, A.deriv(0, j)) for j in range(1, 5)], lamA=a['lam'], LamA=a['Lam'], lamB=b['lam'], LamB=b['Lam'])
    say('base: h(0) %.13f kappa %.8f gamma %.6f  lambda %.13f rbar %.13f Lambda %.13f nu %.10f' % (o.h0, o.kappa, gam, a['lam'][0], a['r'][0], a['Lam'][0], a['nu'][0]))


def taylor():
    """L^1 norms of the Taylor remainders R_0, ..., R_4 along (A) and (B)"""
    E = np.array([2e-2, 1e-2, 5e-3, 2.5e-3, 1.25e-3, 6.25e-4, 3.125e-4, 1.5625e-4, 7.8125e-5, 3.90625e-5]); out = {'eps': E}
    for f in 'AB':
        M = sol(f)
        for sg, nm in ((1, 'p'), (-1, 'm')):
            R = np.full((5, len(E)), np.nan)
            for i, e in enumerate(E):
                if f == 'A' and sg < 0 and e > 6e-3: continue                       # f_eps(1) > 1: not a Lorenz map
                Me = dens(FAM[f](sg * e))
                for n in range(5): R[n, i] = l1_combination([(1.0, Me, Me.H[0])] + [(-(sg * e) ** j / factorial(j), M, M.deriv(j)) for j in range(n + 1)])
            out[f + nm] = R
    np.savez(DATA/'taylor.npz', **out); say('taylor: |R_3|/eps^4 at the smallest step', ['%.4g' % (out[k][3, -1] / E[-1] ** 4) for k in ('Ap', 'Am', 'Bp', 'Bm')])


def local():
    """fifth differences of the density at points of the orbit of 1, scaled as in (10.2)"""
    o = Orb(); xi = np.linspace(-7, 7, 281); prof = lambda s: sum((-1) ** i * comb(5, i) * np.maximum(s * i - xi, 0.0) ** beta for i in range(6)); out = {'xi': xi}; CFG = {1: 5e-5, 5: 2e-5, 10: 1e-5, 15: 1e-5}; MS = {}
    for sg in (1, -1):
        for e in sorted(set(CFG.values())):
            for i in range(6): m = OrbitMesh(famA(sg * i * LD(e)), D=0, P=14); m.solve(tol=2e-16, maxit=150); MS[sg, e, i] = m
    for n, e in CFG.items():
        w = abs(o.vA[n]) * e
        for sg in (1, -1):
            se = int(sg * np.sign(o.vA[n])); q = sum((-1) ** i * comb(5, i) * MS[se, e, i].evaluate(MS[se, e, i].H[0], o.y[n] + LD(w) * xi.astype(LD)) for i in range(6)) / (o.c[n] * w ** beta); p = prof(sg)
            out['n%d_%s' % (n, 'p' if sg > 0 else 'm')] = q; say('local n=%d sign %+d: relative rms deviation %.2e' % (n, sg, np.sqrt(np.mean((q - p) ** 2) / np.mean(p ** 2))))
    np.savez(DATA/'local.npz', **out)


def special():
    """the maps -1 + 0.3 s^0.22 + c s^1.1: third derivative of h_c(0) near the parameter with f_c^2(1) = 0, and fourth differences"""
    aS, alS = LD('0.3'), LD('0.22'); fam = lambda c: power_family([[(aS, 1), (LD(c), 5)], [(1.0, 5)]], [alS]); bs = float(1 / alS - 1)
    def y2(c): F = fam(c); y = F.f(LD(1)); return F.f(y) if y > 0 else -F.f(-y)
    lo, hi = LD('1.29'), LD('1.30')
    for _ in range(90):
        mid = (lo + hi) / 2
        if (y2(mid) > 0) == (y2(hi) > 0): hi = mid
        else: lo = mid
    cs = (lo + hi) / 2; F = fam(cs); y1 = F.f(LD(1)); df2 = F.df(LD(1)) * F.df(y1); yd2 = F.df(y1) + (y1 ** alS) ** 5
    def h3(d): M = OrbitMesh(fam(cs + LD(d)), D=3, P=9, dmax=1e11); M.solve(tol=1e-14, maxit=200); return [float(M.evaluate(M.H[M.T.ix[(n, 0)]], [0.0])[0]) * factorial(n) for n in range(4)]
    v = h3(-1e-7); amp = 2 * v[0] / float(alS * aS ** (1 / alS)) * float(df2) ** (-1 / float(alS)) * float(yd2) ** bs
    x = np.concatenate([np.linspace(-2.8e-3, -2e-4, 14), np.array([-1e-5, 1e-6, 1e-5, 3e-5, 6e-5, 1e-4]), np.linspace(2e-4, 2.8e-3, 14)]); np.savez(DATA/'special.npz', cst=float(cs), beta=bs, x=x, d3=np.array([h3(d)[3] for d in x]), amp=amp, left=v[3])
    say('special: c_* = %.16f, amplitude %.3f, left limit %.5f' % (cs, amp, v[3])); G = lambda c: power_family([[(aS, 1), (LD(c), 5)]], [alS])
    def h0(c): m = OrbitMesh(G(c), D=0, P=12, dmax=1e13, nmax=120); m.solve(tol=3e-16, maxit=300); return float(m.evaluate(m.H[0], np.array([0.0]))[0])
    hc = h0(cs); FD = []; pr = lambda d: amp * d ** bs * sum((-1) ** i * comb(4, i) * i ** bs for i in range(5))
    for d in 2e-3 * 2.0 ** -np.arange(0, 6): w = [sum((-1) ** i * comb(4, i) * (hc if i == 0 else h0(cs + sg * i * LD(d))) for i in range(5)) for sg in (1, -1)]; FD.append((d, w[0], w[1], pr(d)))
    json.dump(FD, open(DATA/'fourthdiff.json', 'w')); say('fourth differences / prediction, right and left:', ' '.join('%.3f/%.3f' % (a / p, b / p) for _, a, b, p in FD))


def steps():
    """errors of lambda'''_delta, and the parameters with f_eps^n(1) = 0, n <= 27"""
    o = Orb(); d = 2e-3 * 2.0 ** (-np.arange(0, 19) / 2.0); out = {'d': d, 'Kst': [o.KA, o.KB]}
    def lamp(mk, e): M = OrbitMesh(mk(e), D=1, P=10); M.solve(); return averages(M)['lam'][1]
    for f in 'AB': a = averages(sol(f))['lam']; out[f] = np.array([(lamp(FAM[f], x) - 2 * a[1] + lamp(FAM[f], -x)) / x ** 2 - a[3] for x in d])
    cf = np.asarray(cfL, float)
    for f in 'AB':
        g = np.linspace(-2.5e-3, 2.5e-3, 400001); y = np.ones_like(g); al = float(AL) + (g if f == 'B' else 0); fc = (1 - g) if f == 'A' else 1.0; Z = []
        for n in range(1, 28):
            u = np.abs(y) ** al; v = -1 + fc * u * np.polynomial.chebyshev.chebval(2 * u - 1, cf); w = np.where(y > 0, v, -v); j = np.nonzero((w[:-1] * w[1:] < 0) & (np.abs(w[:-1] - w[1:]) < 0.5))[0]
            Z += [(n, g[i] - w[i] * (g[i + 1] - g[i]) / (w[i + 1] - w[i])) for i in j]; y = np.where(w == 0, 1e-300, w)
        out['Z' + f] = np.array(Z)
    out['wA'], out['wB'] = o.kappa * abs(o.KA) ** ia, o.kappa * abs(o.KB) ** ia; r = np.abs(out['B']) - out['wB'] * d ** (ia - 3); out['cB'] = float(np.exp(np.mean(np.log(r[:8] / d[:8] ** 2)))); np.savez(DATA/'steps.npz', **out)
    say('steps: |K_*| %.4f %.4f; weights %.4g %.4g; ratios of the errors along (A) to the prediction %.2f to %.2f; special parameters %d and %d' % (abs(o.KA), abs(o.KB), out['wA'], out['wB'], *(lambda q: (q.min(), q.max()))(np.abs(out['A']) / (out['wA'] * d ** (ia - 3))), len(out['ZA']), len(out['ZB'])))


def branches():
    """the exact endpoint formula with one and with two branches"""
    A = sol('A'); F = famA(0.0); G1 = F.G1(LD(0)); hv = lambda x: A.evaluate(A.H[0], x); kap = LD(float(hv(np.array([0.0]))[0])) / (AL * G1 ** (1 / AL)); b = LD(BETA)
    E0 = lambda t: (lambda u: (G1 * u / t) ** b * G1 / F.G1(u))(F.inv(t)); t0 = 1 - F.f(LD(1)); t2 = 1 - F.f(F.f(LD(1)))
    def two(t): sg = 1 - F.inv(2 - t) ** (1 / AL); return E0(t) + sg ** b * E0(sg) / (F.df(1 - sg) * t ** b)
    ta = np.exp(np.linspace(np.log(LD(1e-6)), np.log(t0 * LD(0.999999)), 400)); tb = t0 + (t2 - t0) * np.linspace(LD(1e-6), LD(0.999999), 400); q = lambda t: hv(1 - t) / np.asarray(kap * t ** b, float)
    pa, pb, p2 = np.asarray(E0(ta), float), np.asarray(two(tb), float), np.asarray(E0(tb), float); tg = np.exp(np.linspace(np.log(LD(1e-3)), np.log(LD(0.06)), 201)); gam = np.load(DATA/'endpoint.npz')['gj'][0]
    np.savez(DATA/'branches.npz', t=np.asarray(tg, float), dev=q(tg) - 1, ta=np.asarray(ta, float), pa=pa - 1, tb=np.asarray(tb, float), pb=pb - 1, pa2=p2 - 1, t0=float(t0), t2=float(t2), gamma=gam, top=0.5)
    say('branches: largest differences %.1e (one branch), %.1e (two branches), %.1e (second branch left out)' % (np.max(np.abs(q(ta) / pa - 1)), np.max(np.abs(q(tb) / pb - 1)), np.max(np.abs(q(tb) / p2 - 1))))


def quotients():
    """L^1 distance between central differences of the density and the functions h^[n], n = 1, 2, 3"""
    out = {}
    for f in 'AB':
        o = sol(f); h = [o.deriv(n) for n in range(4)]; out[f] = []; c = {}
        def D(e):
            if e not in c: c[e] = dens(FAM[f](e))
            return c[e]
        for d in (2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4):
            a, b, a2, b2 = D(d), D(-d), D(2 * d), D(-2 * d)
            out[f].append((d, l1_combination([(0.5 / d, a, a.H[0]), (-0.5 / d, b, b.H[0]), (-1.0, o, h[1])]), l1_combination([(1 / d ** 2, a, a.H[0]), (1 / d ** 2, b, b.H[0]), (-2 / d ** 2, o, h[0]), (-1.0, o, h[2])]),
                           l1_combination([(0.5 / d ** 3, a2, a2.H[0]), (-1 / d ** 3, a, a.H[0]), (1 / d ** 3, b, b.H[0]), (-0.5 / d ** 3, b2, b2.H[0]), (-1.0, o, h[3])])))
    json.dump(out, open(DATA/'quotients.json', 'w')); say('quotients: smallest step', out['A'][-1], out['B'][-1])


def checks():
    """Tables 10.1 and 10.2: change under refinement, and differences of the averages"""
    CV, DF = {}, {}
    for f in 'AB':
        M, M2 = sol(f), OrbitMesh(FAM[f](), D=4, P=12, dmax=1e15, nmax=80); M2.solve(); CV[f] = [(L1norm(M, M.deriv(n)), L1norm(M2, M2.deriv(n)), l1_combination([(1.0, M, M.deriv(n)), (-1.0, M2, M2.deriv(n))])) for n in range(1, 5)]
        def av(e, D=0): m = OrbitMesh(FAM[f](LD(e)), D=D, P=10); m.solve(); return averages(m, [crL], [czL])
        a = averages(M, [crL], [czL]); v = {d: (av(d), av(-d)) for d in (2e-4, 1e-4)}; w = {d: (av(d, 4), av(-d, 4)) for d in (4e-6, 1e-6)}; res = {}
        for q in ('lam', 'Lam'):
            D1 = lambda d: (v[d][0][q][0] - v[d][1][q][0]) / (2 * d); D2 = lambda d: (v[d][0][q][0] - 2 * a[q][0] + v[d][1][q][0]) / d ** 2
            res[q] = {1: (4 * D1(1e-4) - D1(2e-4)) / 3, 2: (4 * D2(1e-4) - D2(2e-4)) / 3, 3: (w[4e-6][0][q][1] - 2 * a[q][1] + w[4e-6][1][q][1]) / 4e-6 ** 2, 4: (w[1e-6][0][q][3] - w[1e-6][1][q][3]) / 2e-6}
        DF[f] = dict(formula={q: a[q] for q in ('lam', 'Lam')}, diff=res)
    json.dump(dict(CV=CV, DF=DF), open(DATA/'checks.json', 'w')); say('checks: fourth derivatives of lambda', DF['A']['formula']['lam'][4], DF['A']['diff']['lam'][4], DF['B']['formula']['lam'][4], DF['B']['diff']['lam'][4])


def convergence():
    """derivatives of the averages for other degrees, orbit lengths and gradings"""
    out = []
    for f, kw in [('A', dict(P=8)), ('A', dict(P=10)), ('A', dict(P=12)), ('A', dict(P=10, dmax=1e10)), ('A', dict(P=10, dmax=1e15, nmax=80)), ('A', dict(P=10, tmin=1e-14)), ('A', dict(P=10, ratio=0.5)), ('B', dict(P=8)), ('B', dict(P=10)), ('B', dict(P=12))]:
        M = OrbitMesh(FAM[f](), D=4, **kw); M.solve(); out.append([f, str(kw), M.Nn, len(M.orbit) - 1, averages(M, [crL], [czL]), [L1norm(M, M.deriv(n)) for n in range(1, 5)], [L1norm(M, M.deriv(0, j)) for j in range(1, 5)]])
    json.dump(out, open(DATA/'convergence.json', 'w'))
    for f in 'AB': a = np.array([r[4]['lam'] for r in out if r[0] == f]); say('convergence', f, 'relative spread of lambda and its derivatives', (a.max(0) - a.min(0)) / np.abs(a[0]))


def corr():
    """correlations and variance of s^2 and their derivatives; leading eigenvalues on even functions"""
    from scipy.sparse.linalg import eigs, LinearOperator
    def spectrum(F, k=9):
        M = OrbitMesh(F, D=0, P=8, dmax=1e10, tmin=1e-9); D = np.sqrt(M.w); L = LinearOperator((M.Nn, M.Nn), matvec=lambda v: D * M.apply((np.ravel(v) / D)[None, :])[0], dtype=float)
        w = eigs(L, k=k, which='LM', return_eigenvectors=False, ncv=60, tol=1e-12, v0=D * (1 + np.asarray(M.y, float))); return w[np.argsort(-np.abs(w))]
    def run(M, nmax=60):
        y = np.asarray(M.y, float); ph, dp = y ** 2, 2 * y; H = M.H[:3]; m0, m1 = M.integral(ph * H[0]), M.integral(ph * H[1]); X = np.array([(ph - m0) * H[0], (ph - m0) * H[1] - m1 * H[0], (ph - m0) * H[2] + dp * H[0]]); C, dC, Z, V = [], [], np.zeros_like(X), X.copy()
        for n in range(400):
            if n < nmax: C.append(M.integral(ph * V[0])); dC.append(M.integral(ph * V[1]))
            Z = Z + V; V = M.apply(V); a, b = M.integral(V[0]), M.integral(V[1]); V = np.array([V[0] - a * H[0], V[1] - b * H[0] - a * H[1], V[2] - a * H[2]])
            if M.integral(np.abs(V[1])) < 1e-17: break
        s = 2 * M.integral((ph - m0) * Z[0]) - M.integral((ph - m0) ** 2 * H[0]); ds = 2 * M.integral((ph - m0) * Z[1]) - 2 * m1 * M.integral(Z[0]) - M.integral((ph - m0) ** 2 * H[1]) + 2 * m1 * M.integral((ph - m0) * H[0]); return m0, np.array(C), np.array(dC), s, ds
    w = spectrum(famA()); mu = w[1] if w[1].imag > 0 else w[2]; r = abs(mu); q = {f: run(sol(f)) for f in 'AB'}; n = np.arange(60); vel = {}
    for f in 'AB':
        z = [[v for v in spectrum(FAM[f](s * 1e-4 / k), 5) if abs(v - mu) < 0.05][0] for k in (1, 2) for s in (1, -1)]; vel[f] = (4 * (z[2] - z[3]) / 1e-4 - (z[0] - z[1]) / 2e-4) / 3
    np.savez(DATA/'corr.npz', C=q['A'][1], dA=q['A'][2], dB=q['B'][2], r=r, envC=0.016, envA=0.58, envB=0.26, eigs=w, velA=vel['A'], velB=vel['B'], mean=q['A'][0], var=q['A'][3], dvarA=q['A'][4], dvarB=q['B'][4])
    say('corr: mean %.12f variance %.12f derivatives %.10f %.10f; eigenvalues' % (q['A'][0], q['A'][3], q['A'][4], q['B'][4]), np.round(w, 7), 'velocities', vel, 'bounds %.5f %.4f %.4f' % (np.max(np.abs(q['A'][1]) / r ** n), np.max(np.abs(q['A'][2]) / ((n + 1) * r ** n)), np.max(np.abs(q['B'][2]) / ((n + 1) * r ** n))))


def alpha():
    """first-order response for exponents alpha >= 1/2 (Table E.4): densities, and distribution functions (first_order.py)"""
    from first_order import fam1, First, Dist, error, tv
    DEL = [10.0 ** -k for k in range(2, 9)]; fd = lambda al, a, e: power_family([[(LD(a) * (1 - LD(e)), 1)], [(-LD(a), 1)]], [LD(al)]); out = dict(deltas=DEL, rows={})
    for al, a in (('0.6', '1.9'), ('0.75', '1.8'), ('1', '1.5')):
        kw = dict(P=14, dmax=1e13, nmax=120, tmin=1e-14); M1 = OrbitMesh(fd(al, a, 0), D=1, **kw); M1.solve(tol=1e-15, maxit=600); h1 = M1.H[M1.T.ix[(1, 0)]]; row = dict(a=float(a), n1=L1norm(M1, h1), err=[], dq=[], method='densities')
        for d in DEL:
            P, Q = [OrbitMesh(fd(al, a, s * LD(d)), D=0, **kw) for s in (1, -1)]; [m.solve(tol=2e-16, maxit=600) for m in (P, Q)]; q = [(1 / (2 * d), P, P.H[0]), (-1 / (2 * d), Q, Q.H[0])]; row['dq'].append(l1_combination(q, nsub=8))
            if al != '1': row['err'].append(l1_combination(q + [(-1.0, M1, h1)], nsub=8))
        out['rows'][al] = row
    al, a = '0.9', '1.6'; M = OrbitMesh(fam1(al, a, 0), D=0, P=8, dmax=1e30, nmax=400, tmin=1e-16); M.solve(tol=1e-15, maxit=600); fo = First(M, al, a); row = dict(a=float(a), n1=tv(*fo.grid()), err=[], dq=[], method='distribution functions')
    for d in DEL:
        q = []
        for s in (1, -1): m = OrbitMesh(fam1(al, a, s * LD(d)), D=0, P=8, dmax=1e13, nmax=400, tmin=1e-12); m.solve(tol=1e-15, maxit=600); q.append(Dist(m))
        e, n = error(fo, q[0], q[1], d); row['err'].append(e); row['dq'].append(n)
    out['rows']['0.9'] = row; json.dump(out, open(DATA/'alpha.json', 'w')); say('alpha:', {k: '%.4f' % v['n1'] for k, v in out['rows'].items()}, out['rows']['0.9']['err'])


def remainder():
    """E(delta) for twelve maps, the predicted coefficients of the logarithm and the fits (Table 10.3)"""
    from remainder_size import CASES, run, fam; from periodic_case import mean_A, refine, PER
    DMIN = {'0.3': 2e-5, '0.4': 1e-6, '0.55': 1e-8, '0.65': 1e-9, '0.8': 1e-9, '0.9': 1e-9}; runs, fits = {}, {}
    for al, a, c, m in CASES:
        ds = np.geomspace(1e-2, DMIN[al], int(round(5 * np.log10(1e-2 / DMIN[al]))) + 1)
        for kind in 'pg':
            cc, p = refine(al, a, m, PER[al]) if kind == 'p' else (LD(c), None); r = run(al, a, cc, m, ds, P=15); S = r['S']
            if kind == 'p': mult = float(fam(al, a, cc, m, 0).df(p)); S = r['Sstar'] = 4 * mean_A(r['beta'], r['k'] + 1, mult, int(np.sign(r['K']))) * r['kappa'] * abs(r['K']) ** (1 / r['alpha']); r['p'], r['mult'], r['c_str'] = float(p), mult, str(cc)
            d, E = np.array(r['deltas']), np.array(r['E']); g = r['k'] + 1 - 1 / r['alpha']; s = d < 5e-3; q = E[s] / d[s] ** (1 / r['alpha']); L = np.log(1 / d[s]); X = np.column_stack([L, np.ones(s.sum()), d[s] ** g])
            c3 = np.linalg.lstsq(X / q[:, None], np.ones(len(q)), rcond=None)[0]; c2 = np.linalg.lstsq(X[:, 1:] / q[:, None], 1 - S * L / q, rcond=None)[0]; dev = float(np.max(np.abs(q / (S * L + X[:, 1:] @ c2) - 1)))
            runs[al + kind] = r; fits[al + kind] = dict(S=S, free=c3.tolist(), fixed=c2.tolist(), largest=dev, growth=float(q[-1] / q[0]), n=int(s.sum()), dmin=float(d.min())); say('remainder alpha %s %s: S %.5g, slope/S %.3f, largest deviation with slope S %.3f, growth %.2f' % (al, kind, S, c3[0] / S, dev, q[-1] / q[0]))
            json.dump(dict(runs=runs, fits=fits), open(DATA/'remainder.json', 'w'))


def rho():
    """the five models, the interpolated family and the velocity from data near rho = 28 (Tables 10.5 and 10.6)"""
    from rho_family import RH, FILES, fit, alpha_series, interpolated
    F = {r: fit(FILES[r], r) for r in RH}; L, N = [], []
    for r in RH: a, inv = alpha_series(r, 1); M = dens(cheb_family([F[r][0]], a)); q = averages(M, [F[r][1]], [F[r][2]], clog=inv); L.append(q['Lam'][0]); N.append(q['nu'][0])
    cf, cr, cz = interpolated(F); a, inv = alpha_series(28.0, 5); M = OrbitMesh(cheb_family(cf, a), D=4, P=10); M.solve(); R = averages(M, cr, cz, clog=inv); near = {}
    for deg in (31, 27, 35):
        G0 = fit('q_28.txt', 28.0, deg); G = {h: fit('qd_%.2f.txt' % (28 + h), 28 + h, deg) for h in (-0.02, -0.01, 0.01, 0.02)}; co = []
        for q in range(3): d1 = {h: (G[h][q] - G[-h][q]) / (2 * h) for h in (0.01, 0.02)}; co.append([G0[q], (4 * d1[0.01] - d1[0.02]) / 3])
        a1, i1 = alpha_series(28.0, 2); Mv = OrbitMesh(cheb_family(co[0], a1), D=1, P=10); Mv.solve(); A = averages(Mv, co[1], co[2], clog=i1); near[deg] = (A['Lam'][1], A['nu'][1])
    json.dump(dict(Lam=L, nu=N, deriv=dict(Lam=R['Lam'], nu=R['nu']), near=near[31], near_degrees=near, fits={str(r): F[r][3] for r in RH}), open(DATA/'rho_models.json', 'w')); say('rho: Lambda', L, 'derivatives', R['Lam'], 'nu', R['nu'], 'near', near)


def fit():
    """deviation of f_L, r_L and Z_L from the computed quotient map, roof and integral of z (Figure F.2); crossings and leaves (Figure F.1)"""
    from orbitmesh import _clenshaw
    Q, O = np.loadtxt(ROOT/'data/quotient/q_28.txt'), np.loadtxt(ROOT/'data/quotient/test_points_28.txt'); F = famA(0.0)
    def model(s): s = np.asarray(s, LD); x = 2 * s ** AL - 1; return np.asarray(F.f(s), float), np.asarray(-np.log(s) / LU + _clenshaw(crL, x), float), np.asarray(_clenshaw(czL, x), float)
    f, r, Z = model(Q[:, 0]); g = model(O[:, 0]); say('fit: largest deviations on the grid %.3g %.3g %.3g, at other points %.3g %.3g %.3g' % (*[np.max(np.abs(a - Q[:, k])) for a, k in ((f, 1), (r, 2), (Z, 3))], *[np.max(np.abs(a - O[:, k])) for a, k in ((g[0], 1), (g[1], 2), (g[2], 3))]))
    sl, sz = np.linspace(1e-4, 1, 600), np.geomspace(1e-10, 1e-4, 200); a, b = model(sl), model(sz); np.savez(DATA/'fit.npz', s=Q[:, 0], df=f - Q[:, 1], so=O[:, 0], dfo=g[0] - O[:, 1], sl=sl, r=a[1], Z=a[2], sz=sz, rz=b[1], Zz=b[2], rm=Q[:, 2], Zm=Q[:, 3])
    s, part = [], []
    for ln in open(HERE/'leaves.txt'):
        if ln.startswith('# leaf'): s.append(float(ln.split('=')[1])); part.append([[], []]); k = 0
        elif ln.startswith('# rev'): k = 1
        elif ln.strip(): part[-1][k].append([float(v) for v in ln.split()])
    np.savez(DATA/'section.npz', cross=np.load(DATA/'hist.npz')['cross'], SE=9.846096810243971, dT=[0.530472568753277, 0.847702102038387], s=s, **{'leaf%d' % i: np.array(p[0][::-1] + p[1]) for i, p in enumerate(part)})


def hist(N=4000000):
    """histogram of crossings of the plane z = 27 projected along the stable leaves (Figure 10.1(b)); needs the programs crossings and leafcoord"""
    from scipy.interpolate import PchipInterpolator
    dT = np.array([0.530472568753277, 0.847702102038387]); X = np.frombuffer(subprocess.run([str(HERE/'crossings'), str(N), '5'], capture_output=True).stdout).reshape(-1, 2); side = X[:, 0] * dT[1] - X[:, 1] * dT[0]; Q = np.where((side > 0)[:, None], X, -X)
    o = np.argsort(Q[:, 0]); idx = np.unique(np.concatenate([np.linspace(0, len(o) - 1, 2500).astype(int), np.arange(0, 200), len(o) - 1 - np.arange(0, 200)])); leaf = lambda P: np.array(subprocess.run([str(HERE/'leafcoord')], input='\n'.join('%.15g %.15g' % tuple(p) for p in P), capture_output=True, text=True).stdout.split(), float).reshape(-1, 4)
    r = leaf(Q[o[idx]]); u, i = np.unique(r[:, 0], return_index=True); s = PchipInterpolator(u, r[i, 2])(np.clip(Q[:, 0], u[0], u[-1])) * np.where(side > 0, 1, -1); H, e = np.histogram(s, bins=50, range=(-1, 1), density=True); M = sol('A'); gx, gw = np.polynomial.legendre.leggauss(12)
    pb = np.array([np.sum(M.evaluate(M.H[0], 0.5 * (b - a) * gx + 0.5 * (a + b)) * gw) / 2 for a, b in zip(e[:-1], e[1:])]); se = np.array([np.histogram(q, bins=50, range=(-1, 1), density=True)[0] for q in np.array_split(s, 200)]).std(0, ddof=1) / 200 ** .5
    np.savez(DATA/'hist.npz', c=0.5 * (e[1:] + e[:-1]), H=H, se=se, pb=pb, n=len(s), cross=X[100000:120000]); say('hist: largest difference %.2e' % np.abs(H - pb).max())


def lamfour():
    """the fourth derivative of lambda as a function of the parameter (Figure 10.9); about two hours on one core"""
    kw = dict(D=4, P=8, dmax=1e11, tmin=1e-11); g = np.unique(np.round(np.r_[np.linspace(-2e-4, 2e-4, 321), np.linspace(-2.5e-3, 2.5e-3, 641)], 12)); out = {}
    for f, e in (('A', g), ('B', np.linspace(-2.5e-3, 2.5e-3, 201))):
        v = []
        for x in e: M = OrbitMesh(FAM[f](LD(x)), **kw); M.solve(); v.append(averages(M)['lam'][4])
        out['eps' + f], out['lam' + f] = e, np.array(v); np.savez(DATA/'lamfour.npz', **out)


if __name__ == '__main__':
    for part in sys.argv[1:] or ['base', 'taylor', 'local', 'special', 'steps', 'branches', 'quotients', 'checks', 'convergence', 'corr', 'alpha', 'remainder', 'rho', 'fit']: globals()[part](); say('%s done' % part)
