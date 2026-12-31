"""Step size study: lambda'' and lambda''' of f_L along families (A) and (B) from central differences of
the complex step derivative lambda'(eps) of the discretised problem (cubic spline collocation), and the
parameters near 0 at which the forward orbit of the endpoint 1 hits the discontinuity.  Non-rigorous."""
import numpy as np, json, sys, time
from resp3_common import model, Colloc3, ETA
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
def lamprime(fam, e):
    M = model(fam, e + 1j * ETA); P = Colloc3(M, N); h = P.density()
    return (P.integrate(M.logdf, h)).imag / ETA
out = {}
for fam in ['A', 'B']:
    t0 = time.time()
    l0 = lamprime(fam, 0.0)
    rows = []
    for dl in [2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4, 6.25e-5, 3.125e-5, 1.5625e-5]:
        lp, lm = lamprime(fam, dl), lamprime(fam, -dl)
        rows.append([dl, (lp - lm) / (2 * dl), (lp - 2 * l0 + lm) / dl ** 2])
        print(fam, '%.4e  lam2 %.8f  lam3 %.4f' % tuple(rows[-1]), flush=True)
    out[fam] = dict(lam1=l0, rows=rows)
    print(fam, 'time %.1f' % (time.time() - t0), flush=True)
# special parameters: f_eps^n(1) = 0 for some n <= 40
from resp3_common import cf, AL
from numpy.polynomial import chebyshev as Cc
sp = {}
for fam in ['A', 'B']:
    es = np.linspace(-2.5e-3, 2.5e-3, 200001)
    def fmap(y):
        a = AL if fam == 'A' else AL + es
        s = np.abs(y); u = s ** a; G = u * Cc.chebval(2 * u - 1, cf)
        if fam == 'A': G = (1 - es) * G
        return np.where(y > 0, -1 + G, 1 - G)
    Y = np.ones_like(es); res = []
    for n in range(1, 41):
        Y = fmap(Y)
        sgn = np.sign(Y)
        for i in np.where(sgn[1:] != sgn[:-1])[0]:
            if abs(Y[i]) < 0.05 and abs(Y[i + 1]) < 0.05:
                res.append([n, float(0.5 * (es[i] + es[i + 1]))])
    sp[fam] = res
    print(fam, 'special parameters (n, eps):', [(n, '%.4e' % e) for n, e in res][:40], flush=True)
out['special'] = sp
json.dump(out, open('../splines_results/stepsize.json', 'w'), indent=1)
print('done')
