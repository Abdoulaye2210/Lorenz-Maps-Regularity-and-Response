"""Response at rho = 28 from data near rho = 28 only (second row of Table 10.6).  The quotient map, the roof and the
integral of z are computed from the flow at rho = 28 +- h for h = 0.01, 0.02 (flow/quotp.c, data/quotient/qd_*.txt);
their rho-derivatives at 28 are central differences of the fitted Chebyshev coefficients, extrapolated in h, that is,
they come from the velocity of the quotient map at rho = 28 and not from an interpolation over [27.5, 28.5].  The
response formula with exact parameter derivatives of the discretised operator (exact_ops.py) then gives Lambda'(28) and
nu'(28).  The second derivatives are printed as well; they are not accurate, because the error of the data, about 1e-7,
is divided by h^2.  Floating point.  Usage: python rho_velocity.py [N]"""
import numpy as np, json, sys
from numpy.polynomial import chebyshev as C
from lorenzmap2 import Model
from exact_ops import AnColloc
from rho_models import lu, al, fit as fit3
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
fit = lambda fn, r, deg: np.concatenate(fit3(fn, r, deg)[:3])
out = {'N': N}
for deg in (31, 27, 35):
    n = deg + 1
    F0 = fit('q_28.txt', 28.0, deg); F = {h: fit('qd_%.2f.txt' % (28 + h), 28 + h, deg) for h in (-0.02, -0.01, 0.01, 0.02)}
    d1 = {h: (F[h] - F[-h]) / (2 * h) for h in (0.01, 0.02)}; d2 = {h: (F[h] - 2 * F0 + F[-h]) / h ** 2 for h in (0.01, 0.02)}
    D1 = (4 * d1[0.01] - d1[0.02]) / 3; D2 = (4 * d2[0.01] - d2[0.02]) / 3
    # velocity of the map and size of the change between the two steps
    u = np.linspace(0, 1, 2001); gv = lambda c: u * C.chebval(2 * u - 1, c[:n])
    dv = np.abs(gv(d1[0.01]) - gv(d1[0.02])).max(); dv2 = np.abs(gv(d2[0.01]) - gv(d2[0.02])).max()
    def model(e, D1=D1, D2=D2):
        c = F0 + e * D1 + 0.5 * e ** 2 * D2; r = 28.0 + e
        return Model(c[:n], al(r), c[n:2 * n], 1 / lu(r), c[2 * n:])
    P = AnColloc(model, N, k=3); P.setup(r=0.02, M=32); res = P.response(nmax=2, observables=('logdf', 'r', 'Z'))
    out[str(deg)] = {'Lam': res['Lam'], 'nu': res['nu'], 'dv': float(dv), 'dv2': float(dv2)}
    print("degree %d: Lambda(28) %.10f Lambda' %.9f Lambda'' %.8f | nu %.8f nu' %.8f nu'' %.7f | change of dG/drho between steps %.1e, of d2G %.1e" %
          (deg, *res['Lam'], *res['nu'], dv, dv2), flush=True)
json.dump(out, open('../splines_results/rho_velocity.json', 'w'), indent=1)
