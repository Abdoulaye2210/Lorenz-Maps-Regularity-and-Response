"""Correlations and asymptotic variance of the observable phi(s) = s^2 for f_L, and their
derivatives along families (A) and (B): response formula (Theorem E), complex step, central
differences.  Cubic spline collocation.  Non-rigorous numerics."""
import numpy as np, json, sys
from lorenzmap2 import Model, Colloc3

m = json.load(open('../model/model.json'))
cf = np.array([float(x) for x in m['f_cheb']]); cr = np.array([float(x) for x in m['r_cheb']]); cz = np.array([float(x) for x in m['Z_cheb']])
LU = (-11 + np.sqrt(1201.0)) / 2; AL = (8 / 3) / LU; CL = 1 / LU
ETA = 1e-30
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
NMAX = 60
phi = lambda s: s ** 2

def model(fam, e):
    if fam == 'A': return Model(cf * (1 - e), AL, cr, CL, cz)
    return Model(cf, AL + e, cr, CL, cz)

def stats(P, h):
    """mu(phi), correlations C_n(phi,phi), n < NMAX, and sigma^2, for density h (real or complex)"""
    y = P.y; mu = P.integrate(phi, h)
    pt = lambda s: phi(s) - mu
    w = pt(y) * h; w = w - P.mass(w) * h            # phi_tilde h, zero mean
    Cn = []; v = w.copy()
    for n in range(NMAX):
        Cn.append(P.integrate(pt, v)); v = P.K(v); v = v - P.mass(v) * h
    z = P.resolvent(w, h)
    sig2 = 2 * P.integrate(pt, z) - P.integrate(lambda s: pt(s) ** 2, h)
    return mu, np.array(Cn), sig2, z, w

out = {'N': N}
P0 = Colloc3(model('A', 0.0), N); h0 = P0.density().real
mu0, C0, s20, z0, w0 = stats(P0, h0)
# modulus and argument of the largest nontrivial eigenvalues on even functions (a complex pair; see gap.py)
ev = json.load(open('../splines_results/gap.json'))['4096']['even'][1]; ev = complex(ev[0], abs(ev[1]))
out['rate_even'] = abs(ev); out['arg_even'] = float(np.angle(ev)); out['mu'] = mu0; out['sigma2'] = s20; out['C'] = list(C0)
# C_n = Re(c z^n) + smaller terms: least squares fit of c on 12 <= n <= 45 with weights |z|^(-n)
nn = np.arange(12, 46); X = np.column_stack([np.cos(nn * out['arg_even']), -np.sin(nn * out['arg_even'])])
fit = np.linalg.lstsq(X, C0[12:46] / out['rate_even'] ** nn, rcond=None)[0]; out['pair_coef'] = [float(v) for v in fit]
out['pair_err'] = float(np.abs(X @ fit - C0[12:46] / out['rate_even'] ** nn).max() / np.hypot(*fit))
print("mu=%.12f sigma2=%.12f  eigenvalue pair (even): modulus %.6f argument %.6f; coefficient %.5f, relative misfit %.2e" % (mu0, s20, out['rate_even'], out['arg_even'], np.hypot(*fit), out['pair_err']))
for fam in ['A', 'B']:
    # complex step: exact derivative of the discretised quantities
    Pc = Colloc3(model(fam, 1j * ETA), N); hc = Pc.density()
    muc, Cc, s2c, _, _ = stats(Pc, hc)
    dC = Cc.imag / ETA; ds2_cs = s2c.imag / ETA
    # response formula of Theorem E for the variance
    K1 = lambda x: Pc.K(x.astype(complex)).imag / ETA
    h1 = P0.resolvent(K1(h0), h0).real
    mudot = P0.integrate(phi, h1)
    pt0 = lambda s: phi(s) - mu0
    wdot = -mudot * h0 + pt0(P0.y) * h1
    zdot = P0.resolvent(wdot + K1(z0), h0).real
    ds2_f = 2 * (P0.integrate(lambda s: -mudot + 0 * s, z0) + P0.integrate(pt0, zdot)) \
        - (P0.integrate(lambda s: -2 * mudot * pt0(s), h0) + P0.integrate(lambda s: pt0(s) ** 2, h1))
    # central differences
    S2 = {}
    for dl in [2e-3, 1e-3, 5e-4]:
        for sg in [1, -1]:
            Px = Colloc3(model(fam, sg * dl), N); hx = Px.density().real
            S2[(dl, sg)] = stats(Px, hx)[2]
    fd = {dl: (S2[(dl, 1)] - S2[(dl, -1)]) / (2 * dl) for dl in [2e-3, 1e-3, 5e-4]}
    rich = (4 * fd[5e-4] - fd[1e-3]) / 3
    # correlation derivative bound check: |dC_n| / ((n+1) rate^n)
    ratio = np.abs(dC) / ((np.arange(NMAX) + 1) * out['rate_even'] ** np.arange(NMAX))
    out[fam] = dict(dC=list(dC), ds2_cs=ds2_cs, ds2_formula=ds2_f, ds2_fd={str(k): v for k, v in fd.items()}, ds2_rich=rich,
                    max_ratio=float(ratio.max()))
    print(fam, "dsigma2: formula %.10f  complex step %.10f  differences %s  Richardson %.10f  max|dC_n|/((n+1)r^n)=%.3f" %
          (ds2_f, ds2_cs, {k: '%.8f' % v for k, v in fd.items()}, rich, ratio.max()))
    print(fam, "C_n:", ' '.join('%.2e' % c for c in C0[:12]))
    print(fam, "dC_n:", ' '.join('%.2e' % c for c in dC[:12]))
json.dump(out, open('../splines_results/corr3.json', 'w'), indent=1)
print('done')
