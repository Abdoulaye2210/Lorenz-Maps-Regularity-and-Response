"""Independent check of the figure data: density, its first two derivatives in the parameter and the correlation functions.
Shares no code with orbitmesh.py: piecewise linear functions on a uniform grid of [0,1] (all functions are even), power method, central differences.
usage: python3 independent_check.py      (about 15 seconds)"""
import json, pathlib, numpy as np
HERE = pathlib.Path(__file__).resolve().parent; load = lambda n: np.load(HERE/'data'/(n + '.npz'))
c = np.array([float(x) for x in json.load(open(HERE.parent/'model/model.json'))['f_cheb']]); ch = np.polynomial.chebyshev
lu = (-11 + np.sqrt(1201)) / 2; al0 = 8 / (3 * lu); N = 200000; y = np.linspace(0, 1, N + 1)
S = lambda u: ch.chebval(2 * u - 1, c); dS = lambda u: 2 * ch.chebval(2 * u - 1, ch.chebder(c)); S0 = S(np.zeros(1))[0]


def operator(fac, al):
    """f(s) = -1 + fac*G(s^al); the two inverse branches at the grid points"""
    G = lambda u: fac * u * S(u); dG = lambda u: fac * (S(u) + u * dS(u))

    def inv(v):
        u = np.clip(v / (fac * S0), 0, 1)
        for _ in range(60):
            du = (G(u) - v) / dG(u); u = np.clip(u - du, 1e-300, 1.0)
            if np.max(np.abs(du)) < 1e-15: break
        return u
    r = y <= -1 + G(1.0); B = []
    for u, mask in ((inv(np.where(r, 1 + y, 1.0)), r), (inv(1 - y), np.ones_like(r))):
        x = u ** (1 / al); j = np.minimum((x * N).astype(int), N - 1); B.append((j, x * N - j, u ** (1 / al - 1) / (al * dG(u)) * mask))
    return B


def L(B, h): return sum(g * ((1 - w) * h[j] + w * h[j + 1]) for j, w, g in B)


def integral(f): return (f.sum() - 0.5 * (f[0] + f[-1])) / N * 2


def density(p, h=None):
    B = operator(*p); h = np.where(y < 1, 1 - y, 0.0) if h is None else h
    for _ in range(400):
        n = L(B, h); n /= integral(n); d = np.max(np.abs(n - h)); h = n
        if d < 6e-15: break
    return h, B


def correlations(h, B, n):
    phi = y ** 2; v = (phi - integral(phi * h)) * h; out = []
    for _ in range(n): out.append(integral(phi * v)); v = L(B, v)
    return np.array(out)


FAM = {'A': lambda e: (1 - e, al0), 'B': lambda e: (1.0, al0 + e)}
at = lambda f, x: np.interp(np.abs(x), y, f)

if __name__ == '__main__':
    h0, B0 = density((1.0, al0)); M, V, C = load('model'), load('derivs'), load('corr')
    print('h:         largest difference %.1e' % np.max(np.abs(at(h0, M['x']) - M['h'])))
    c0 = correlations(h0, B0, 60); print('C_n:       largest difference %.1e, C_0 = %.6f' % (np.max(np.abs(c0 - C['C'])), c0[0]))
    for name, fam in FAM.items():
        d1, d2, d3 = 2e-5, 2e-4, 1e-5; x = V['x']
        q1 = (density(fam(d1), h0)[0] - density(fam(-d1), h0)[0]) / (2 * d1); q2 = (density(fam(d2), h0)[0] - 2 * h0 + density(fam(-d2), h0)[0]) / d2 ** 2
        print('family (%s): h^[1] largest difference %.1e (maximum %.2f); h^[2] mean difference %.1e (maximum %.0f)' % (name, np.max(np.abs(at(q1, x) - V[name + '1'])), np.abs(V[name + '1']).max(), np.mean(np.abs(at(q2, x) - V[name + '2'])), np.abs(V[name + '2']).max()))
        dc = (correlations(*density(fam(d3), h0), 60) - correlations(*density(fam(-d3), h0), 60)) / (2 * d3); print('            dC_n largest difference %.1e (maximum %.2f)' % (np.max(np.abs(dc - C['d' + name])), np.abs(C['d' + name]).max()))
