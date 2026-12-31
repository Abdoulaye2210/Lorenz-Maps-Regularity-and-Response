"""Errors of the central differences of the exact derivative lambda'(eps) of the discretised problem
(complex step), against the formula values computed with exact parameter derivatives of the discretised
operator (exact_ops.py), on a grid of N cells (default 32768).  Floating point.
Usage: python stepsize_refine.py [N]      writes stepsize_N.json"""
import numpy as np, json, sys, time
from resp3_common import model, Colloc3, ETA
from exact_ops import AnColloc
N = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
def lamprime(fam, e):
    M = model(fam, e + 1j * ETA); P = Colloc3(M, N); h = P.density()
    return (P.integrate(M.logdf, h)).imag / ETA
out = {'N': N}
for fam in 'AB':
    t0 = time.time()
    P = AnColloc(lambda e: model(fam, e), N, k=3); P.setup(r=0.005, M=32); f = P.response(nmax=4)['logdf']
    l0 = lamprime(fam, 0.0); rows = []
    for dl in [2e-3, 1e-3, 5e-4, 2.5e-4, 1.25e-4, 6.25e-5, 3.125e-5, 1.5625e-5]:
        lp, lm = lamprime(fam, dl), lamprime(fam, -dl)
        rows.append([dl, (lp - lm) / (2 * dl), (lp - 2 * l0 + lm) / dl ** 2])
    out[fam] = {'formula': f, 'lam3_formula': f[3], 'lam1': l0, 'rows': rows}
    print(fam, "lambda''' formula %.4f  lambda'''' formula %.5g" % (f[3], f[4]), '| errors of third derivative', ' '.join('%.3g' % (r[2] - f[3]) for r in rows),
          '| 6 (second difference error)/delta^2', ' '.join('%.4g' % (6 * (r[1] - f[2]) / r[0] ** 2) for r in rows), '%.0fs' % (time.time() - t0), flush=True)
json.dump(out, open('../splines_results/stepsize_%d.json' % N, 'w'), indent=1)
