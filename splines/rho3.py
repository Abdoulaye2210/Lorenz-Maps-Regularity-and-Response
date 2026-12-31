"""Dependence on the Rayleigh number (Section 10.7): values of Lambda and nu for the fitted models at
rho = 27.5, ..., 28.5, response along the interpolated family at rho = 28 with differenced operators, and
finite differences along that family (rows "differences" and "quartic" of Table 10.6).  The row "formula"
comes from rho_exact.py.  Cubic spline collocation.  Non-rigorous numerics."""
import numpy as np, json, sys
from lorenzmap2 import Colloc3

from rho_models import RH, fits, model
for r in RH: print("rho=%.2f fit residuals f %.2e r %.2e Z %.2e" % (r, *fits[r][3]))

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
ETA = 1e-30
def evaluate(M):
    P = Colloc3(M, N); h = P.density()
    l = P.integrate(M.logdf, h); rb = P.integrate(M.r, h); zi = P.integrate(M.Z, h)
    return P, h, l, rb, zi

vals = {}
for r in RH:
    _, _, l, rb, zi = evaluate(model(r))
    vals[float(r)] = (l.real, rb.real, zi.real, (l / rb).real, (zi / rb).real)
    print("rho=%.2f lambda=%.12f rbar=%.12f Lambda=%.12f nu=%.10f" % (r, l.real, rb.real, (l / rb).real, (zi / rb).real))

# response at rho = 28
r0 = 28.0
P, h0, l0, rb0, zi0 = evaluate(model(r0)); h0 = h0.real
def Kc(e, x): return Colloc3(model(r0 + e + 1j * ETA), N).K(x.astype(complex)).imag / ETA
def opder(x, dl=5e-3):
    K1 = Kc(0.0, x); r2 = {}; r3 = {}
    for d in (2 * dl, dl):
        Kp, Km = Kc(d, x), Kc(-d, x); r2[d] = (Kp - Km) / (2 * d); r3[d] = (Kp - 2 * K1 + Km) / d ** 2
    return K1, (4 * r2[dl] - r2[2 * dl]) / 3, (4 * r3[dl] - r3[2 * dl]) / 3
K1h0, K2h0, K3h0 = opder(h0)
h1 = P.resolvent(K1h0, h0).real
K1h1, K2h1, _ = opder(h1)
h2 = P.resolvent(K2h0 + 2 * K1h1, h0).real
K1h2, _, _ = opder(h2)
h3 = P.resolvent(K3h0 + 3 * K2h1 + 3 * K1h2, h0).real
def fun_derivs(F, dl=1e-3):
    F1 = lambda e: (lambda s: F(r0 + e + 1j * ETA)(s).imag / ETA)
    return [lambda s: F(r0)(s).real, F1(0.0), lambda s: (F1(dl)(s) - F1(-dl)(s)) / (2 * dl),
            lambda s: (F1(dl)(s) - 2 * F1(0.0)(s) + F1(-dl)(s)) / dl ** 2]
binom = [[1], [1, 1], [1, 2, 1], [1, 3, 3, 1]]
hs = [h0, h1, h2, h3]
def series(F):
    d = fun_derivs(F)
    return [sum(binom[n][j] * P.integrate(d[n - j], hs[j]).real for j in range(n + 1)) for n in range(4)]
lam = series(lambda r: model(r).logdf); rb = series(lambda r: model(r).r); zi = series(lambda r: model(r).Z)
def quot(l, r):
    q0 = l[0] / r[0]; q1 = (l[1] - q0 * r[1]) / r[0]; q2 = (l[2] - 2 * q1 * r[1] - q0 * r[2]) / r[0]
    q3 = (l[3] - 3 * q2 * r[1] - 3 * q1 * r[2] - q0 * r[3]) / r[0]
    return [q0, q1, q2, q3]
Lam = quot(lam, rb); nu = quot(zi, rb)
print("formula at 28: Lam %.12f  Lam' %.8f  Lam'' %.8f  Lam''' %.6f" % tuple(Lam))
print("               nu  %.10f  nu' %.8f  nu'' %.8f  nu''' %.6f" % tuple(nu))
# differences of the interpolated family
fd = {}
for dl in [0.1, 0.05, 0.025]:
    vv = {}
    for k in (-2, -1, 1, 2):
        _, _, l, rbb, zz = evaluate(model(r0 + k * dl)); vv[k] = ((l / rbb).real, (zz / rbb).real)
    L0, n0 = Lam[0], nu[0]
    fd[dl] = dict(d1L=(vv[1][0] - vv[-1][0]) / (2 * dl), d2L=(vv[1][0] - 2 * L0 + vv[-1][0]) / dl ** 2,
                  d1n=(vv[1][1] - vv[-1][1]) / (2 * dl), d2n=(vv[1][1] - 2 * n0 + vv[-1][1]) / dl ** 2,
                  d3L=(vv[2][0] - 2 * vv[1][0] + 2 * vv[-1][0] - vv[-2][0]) / (2 * dl ** 3))
    print("family differences dl=%.3f: Lam' %.8f Lam'' %.8f Lam''' %.5f nu' %.8f nu'' %.8f" %
          (dl, fd[dl]['d1L'], fd[dl]['d2L'], fd[dl]['d3L'], fd[dl]['d1n'], fd[dl]['d2n']))
rich = {k: (4 * fd[0.025][k] - fd[0.05][k]) / 3 for k in fd[0.05]}
print("Richardson:", rich)
# five point stencils on the fitted values (h = 0.25)
Lv = np.array([vals[float(r)][3] for r in RH]); nv = np.array([vals[float(r)][4] for r in RH]); hh = 0.25
st1 = lambda v: (v[0] - 8 * v[1] + 8 * v[3] - v[4]) / (12 * hh)
st2 = lambda v: (-v[0] + 16 * v[1] - 30 * v[2] + 16 * v[3] - v[4]) / (12 * hh ** 2)
print("five point stencils: Lam' %.8f Lam'' %.8f   nu' %.8f nu'' %.8f" % (st1(Lv), st2(Lv), st1(nv), st2(nv)))
json.dump(dict(N=N, fits={str(r): list(fits[r][3]) for r in RH}, vals={str(k): v for k, v in vals.items()},
               lam=lam, rbar=rb, zint=zi, Lam=Lam, nu=nu, fd={str(k): v for k, v in fd.items()}, rich=rich,
               stencil=dict(dLam=st1(Lv), d2Lam=st2(Lv), dnu=st1(nv), d2nu=st2(nv))), open('../splines_results/rho3.json', 'w'), indent=1)
print('done')
