"""First and second order response of f_L along families (A) and (B):
response formula, complex step derivative of the discretised fixed point, finite differences,
and convergence in the number of cells.  Piecewise linear collocation; Appendix E.1.  Non-rigorous numerics."""
import numpy as np, json, sys, time
from numpy.polynomial import chebyshev as C
from lorenzmap2 import Model, Colloc, spline_even, op_derivs

m = json.load(open('../model/model.json'))
cf = np.array([float(x) for x in m['f_cheb']]); cr = np.array([float(x) for x in m['r_cheb']]); cz = np.array([float(x) for x in m['Z_cheb']])
LU = (-11 + np.sqrt(1201.0)) / 2; AL = (8 / 3) / LU; CL = 1 / LU
crd = C.chebder(cr); crdd = C.chebder(crd)

def model(fam, e):
    if fam == 'A': return Model(cf * (1 - e), AL, cr, CL, cz)
    return Model(cf, AL + e, cr, CL, cz)

M0 = model('A', 0.0)
def obs(fam):
    """phi_dot, phi_ddot (log f'), r_dot, r_ddot at eps = 0"""
    if fam == 'A':
        return (lambda s: -np.ones_like(s), lambda s: -np.ones_like(s),
                lambda s: np.zeros_like(s), lambda s: np.zeros_like(s))
    def phid(s):
        u = s ** AL; return 1 / AL + M0.G2(u) / M0.G1(u) * u * np.log(s) + np.log(s)
    def phidd(s):
        u = s ** AL; G1, G2, G3 = M0.G1(u), M0.G2(u), M0.G3(u)
        return -1 / AL ** 2 + u * np.log(s) ** 2 * ((G2 + u * G3) * G1 - u * G2 ** 2) / G1 ** 2
    def rd(s):
        u = s ** AL; return 2 * C.chebval(2 * u - 1, crd) * u * np.log(s)
    def rdd(s):
        u = s ** AL; return np.log(s) ** 2 * u * (4 * C.chebval(2 * u - 1, crdd) * u + 2 * C.chebval(2 * u - 1, crd))
    return phid, phidd, rd, rdd

def vfun(fam):
    if fam == 'A': return lambda s: -M0.G(s ** AL)
    return lambda s: M0.G1(s ** AL) * s ** AL * np.log(s ** AL) / AL

def Lam_derivs(l, r, l1, r1, l2, r2):
    L1 = (l1 * r - l * r1) / r ** 2
    L2 = l2 / r - 2 * l1 * r1 / r ** 2 - l * r2 / r ** 2 + 2 * l * r1 ** 2 / r ** 3
    return L1, L2

L1n = lambda P, v: P.d * np.abs(v).sum()
DCS = 1e-30
out = {'levels': {}}
levels = [int(x) for x in sys.argv[1:]] or [2 ** 14, 2 ** 15, 2 ** 16, 2 ** 17]
store = {}
for N in levels:
    t0 = time.time()
    P = Colloc(M0, N); h0 = P.density()
    lam = P.integrate(M0.logdf, h0).real; rb = P.integrate(M0.r, h0).real
    rec = {'lam': lam, 'rbar': rb, 'Lam': lam / rb}
    for fam in ['A', 'B']:
        phid, phidd, rd, rdd = obs(fam)
        # (1) response formula with the discrete resolvent
        hf = P.resolvent(P.Ldot_h(h0, vfun(fam)), h0).real
        # (2) complex step derivative of the discretised fixed point
        Mc = model(fam, 1j * DCS); Pc = Colloc(Mc, N); hc = Pc.density()
        hcs = hc.imag / DCS
        lam_cs = Pc.integrate(Mc.logdf, hc).imag / DCS; rb_cs = Pc.integrate(Mc.r, hc).imag / DCS
        lam_f = P.integrate(phid, h0).real + P.integrate(M0.logdf, hf).real
        rb_f = P.integrate(rd, h0).real + P.integrate(M0.r, hf).real
        # (3) second order: hdd = R(L2 h0 + 2 L1 hdot); L1 by complex step on the collocation
        #     operator, L2 by second differences of eps -> K_eps h0 (Richardson, delta = 2e-3, 1e-3)
        L1h1 = Pc.K(hcs.astype(complex)).imag / DCS
        D2op = {}
        for dl in (2e-3, 1e-3):
            Kp = Colloc(model(fam, dl), N).K(h0).real; Km = Colloc(model(fam, -dl), N).K(h0).real
            D2op[dl] = (Kp - 2 * P.K(h0).real + Km) / dl ** 2
        L2h0 = (4 * D2op[1e-3] - D2op[2e-3]) / 3
        q2 = L2h0 + 2 * L1h1; q2[0] = q2[-1] = 0.0
        hdd = P.resolvent(q2, h0).real
        lam2 = P.integrate(phidd, h0).real + 2 * P.integrate(phid, hcs).real + P.integrate(M0.logdf, hdd).real
        rb2 = P.integrate(rdd, h0).real + 2 * P.integrate(rd, hcs).real + P.integrate(M0.r, hdd).real
        Lf1, _ = Lam_derivs(lam, rb, lam_f, rb_f, 0, 0)
        Lc1, Lc2 = Lam_derivs(lam, rb, lam_cs, rb_cs, lam2, rb2)
        rec[fam] = dict(hf_L1=L1n(P, hf), hcs_L1=L1n(P, hcs), diff_f_cs=L1n(P, hf - hcs), hdd_L1=L1n(P, hdd),
                        dlam_f=lam_f, dlam_cs=lam_cs, drb_f=rb_f, drb_cs=rb_cs, dLam_f=Lf1, dLam_cs=Lc1,
                        d2lam=lam2, d2rb=rb2, d2Lam=Lc2)
        store[(N, fam)] = (hf, hcs, hdd)
        print("N=%7d fam %s |hf|=%.6f |hcs|=%.6f |hf-hcs|=%.2e |hdd|=%.5f  dLam f=%.8f cs=%.8f  d2lam=%.6f d2Lam=%.6f" %
              (N, fam, rec[fam]['hf_L1'], rec[fam]['hcs_L1'], rec[fam]['diff_f_cs'], rec[fam]['hdd_L1'], Lf1, Lc1, lam2, Lc2), flush=True)
    store[(N, 'h0')] = h0
    out['levels'][str(N)] = rec
    print("   N=%d lam=%.12f rbar=%.12f Lam=%.12f  (%.1fs)" % (N, lam, rb, lam / rb, time.time() - t0), flush=True)

# convergence of hdot and hddot between successive levels (compare on the coarse nodes)
conv = {}
for a, b in zip(levels[:-1], levels[1:]):
    for fam in ['A', 'B']:
        for j, nm in enumerate(['hf', 'hcs', 'hdd']):
            u = store[(a, fam)][j]; v = store[(b, fam)][j][::b // a]
            conv['%s_%s_%d' % (fam, nm, a)] = 2.0 / a * np.abs(u - v).sum()
out['conv'] = conv
for k, v in conv.items(): print(k, '%.3e' % v)

# finite differences at one level
NF = levels[-1]
P = Colloc(M0, NF); h0 = store[(NF, 'h0')]
lam0 = out['levels'][str(NF)]['lam']; rb0 = out['levels'][str(NF)]['rbar']
fdres = {}
for fam in ['A', 'B']:
    hf, hcs, hdd = store[(NF, fam)]
    hs = {}; vals = {}
    for dl in [4e-3, 2e-3, 1e-3]:
        for sg in [1, -1]:
            Mx = model(fam, sg * dl); Px = Colloc(Mx, NF); hx = Px.density().real
            hs[(dl, sg)] = hx; vals[(dl, sg)] = (Px.integrate(Mx.logdf, hx).real, Px.integrate(Mx.r, hx).real)
    rec = {}
    for dl in [4e-3, 2e-3, 1e-3]:
        D1 = (hs[(dl, 1)] - hs[(dl, -1)]) / (2 * dl)
        D2 = (hs[(dl, 1)] - 2 * h0 + hs[(dl, -1)]) / dl ** 2
        lp, rp = vals[(dl, 1)]; lm, rm = vals[(dl, -1)]
        Lp, Lm = lp / rp, lm / rm
        rec[str(dl)] = dict(D1_cs=L1n(P, D1 - hcs), D1_f=L1n(P, D1 - hf), D2_hdd=L1n(P, D2 - hdd),
                            dlam=(lp - lm) / (2 * dl), dLam=(Lp - Lm) / (2 * dl),
                            d2lam=(lp - 2 * lam0 + lm) / dl ** 2, d2Lam=(Lp - 2 * lam0 / rb0 + Lm) / dl ** 2)
        rec[str(dl)]['_D1'] = D1; rec[str(dl)]['_D2'] = D2
    # Richardson extrapolation from (2e-3, 1e-3)
    R1 = (4 * rec['0.001']['_D1'] - rec['0.002']['_D1']) / 3
    R2 = (4 * rec['0.001']['_D2'] - rec['0.002']['_D2']) / 3
    rec['rich'] = dict(D1_cs=L1n(P, R1 - hcs), D1_f=L1n(P, R1 - hf), D2_hdd=L1n(P, R2 - hdd),
                       dlam=(4 * rec['0.001']['dlam'] - rec['0.002']['dlam']) / 3,
                       dLam=(4 * rec['0.001']['dLam'] - rec['0.002']['dLam']) / 3,
                       d2lam=(4 * rec['0.001']['d2lam'] - rec['0.002']['d2lam']) / 3,
                       d2Lam=(4 * rec['0.001']['d2Lam'] - rec['0.002']['d2Lam']) / 3)
    for k in list(rec):
        for kk in ['_D1', '_D2']: rec[k].pop(kk, None)
    fdres[fam] = rec
    for k, v in rec.items(): print(fam, k, {kk: ('%.3e' % vv if abs(vv) < 1e-2 else '%.8f' % vv) for kk, vv in v.items()})
out['fd'] = fdres; out['NF'] = NF
json.dump(out, open('../splines_results/resp2.json', 'w'), indent=1)
print('done')
