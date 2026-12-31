"""Numerical experiment for exponents alpha >= 1/2 (Appendix E.3, Table E.1): maps f(s) = -1 + c s^alpha (odd), family
c_eps = (1 - eps) c, which moves the images of the endpoints.  Difference quotients of the
invariant density in L^1 (piecewise linear collocation on a fine grid).  Non-rigorous numerics."""
import numpy as np, json, sys
from lorenzmap2 import Model, Colloc

cases = [(0.6, 1.9), (0.75, 1.8), (0.9, 1.6), (1.0, 1.5)]
NS = [int(x) for x in sys.argv[1:]] or [2 ** 17, 2 ** 18]
deltas = [8e-3, 4e-3, 2e-3, 1e-3]
out = {}
for al, c in cases:
    res = {}
    for N in NS:
        hs = {}
        P0 = Colloc(Model(np.array([c]), al), N); h0 = P0.density()
        for dl in deltas:
            for sg in (1, -1):
                hs[(dl, sg)] = Colloc(Model(np.array([c * (1 - sg * dl)]), al), N).density()
        D = {dl: (hs[(dl, 1)] - hs[(dl, -1)]) / (2 * dl) for dl in deltas}
        L1 = lambda v: P0.d * np.abs(v).sum()
        vf = lambda s: -c * s ** al                      # velocity on (0,1]
        hf = P0.resolvent(P0.Ldot_h(h0, vf), h0, maxit=20000)
        rec = dict(normD={str(d): L1(D[d]) for d in deltas},
                   diffD={str(deltas[i]): L1(D[deltas[i]] - D[deltas[i + 1]]) for i in range(len(deltas) - 1)},
                   errF={str(d): L1(D[d] - hf) for d in deltas}, normF=L1(hf), infcd=c * al)
        res[str(N)] = rec
        print("alpha=%.2f c=%.2f N=%d  inf f'=%.3f  |D_delta|_1: %s  |D_delta - D_delta/2|_1: %s  |D_delta - hdot|_1: %s  |hdot|_1=%.4f" %
              (al, c, N, c * al, ' '.join('%.4f' % v for v in rec['normD'].values()),
               ' '.join('%.2e' % v for v in rec['diffD'].values()), ' '.join('%.2e' % v for v in rec['errF'].values()), rec['normF']),
              flush=True)
    out[str(al)] = dict(c=c, res=res)
json.dump(out, open('../splines_results/alpha_exp.json', 'w'), indent=1)
print('done')
