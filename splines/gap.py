"""Largest eigenvalues of modulus < 1 of the discretised transfer operator of f_L on all functions, on even
functions and on odd functions (f_L is odd, so both parities are invariant).  Arnoldi iteration for the cubic
spline collocation operator.  Floating point.  Usage: python gap.py [N ...]   writes gap.json"""
import numpy as np, json, sys
from scipy.sparse.linalg import LinearOperator, eigs
from resp3_common import model, Colloc3
NS = [int(x) for x in sys.argv[1:]] or [1024, 2048, 4096]
out = {}
for N in NS:
    P = Colloc3(model('A', 0.0), N); n = N + 1; m = N // 2
    def mv_even(v):
        w = np.concatenate([v[::-1], v[1:]]); return P.K(w)[m:]
    def mv_odd(v):
        w = np.concatenate([-v[::-1], [0.0], v]); return P.K(w)[m + 1:]
    ee = eigs(LinearOperator((m + 1, m + 1), matvec=lambda v: mv_even(v.ravel())), k=8, ncv=80, tol=1e-10, return_eigenvectors=False)
    eo = eigs(LinearOperator((m, m), matvec=lambda v: mv_odd(v.ravel())), k=8, ncv=80, tol=1e-10, return_eigenvectors=False)
    ee = ee[np.argsort(-np.abs(ee))]; eo = eo[np.argsort(-np.abs(eo))]
    out[N] = {'even': [[float(z.real), float(z.imag)] for z in ee], 'odd': [[float(z.real), float(z.imag)] for z in eo]}
    print('N=%d even: %s' % (N, ' '.join('%.6f%+.6fi (%.6f)' % (z.real, z.imag, abs(z)) for z in ee[:5])))
    print('       odd: %s' % ' '.join('%.6f%+.6fi (%.6f)' % (z.real, z.imag, abs(z)) for z in eo[:5]), flush=True)
json.dump(out, open('../splines_results/gap.json', 'w'), indent=1)
