"""Derivatives with respect to rho at rho = 28 along the interpolated family of rho_models.py, orders 1 to 3, with exact
parameter derivatives of the discretised operator (exact_ops.py); first row of Table 10.6.  Floating point.
Usage: python rho_exact.py [N ...]"""
import sys, json
from rho_models import model
from exact_ops import AnColloc
Ns = [int(x) for x in sys.argv[1:]] or [4096, 8192, 16384]
out = {}
for N in Ns:
    P = AnColloc(lambda e: model(28.0 + e), N, k=3); P.setup(r=0.05, M=32)
    res = P.response(nmax=3, observables=('logdf', 'r', 'Z'))
    out[str(N)] = {'Lam': res['Lam'], 'nu': res['nu']}
    print('N=%d Lambda: %s   nu: %s' % (N, ' '.join('%.10g' % v for v in res['Lam']), ' '.join('%.10g' % v for v in res['nu'])), flush=True)
json.dump(out, open('../splines_results/rho_exact.json', 'w'), indent=1)
