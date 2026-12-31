"""Response of f_L to third order along families (A) and (B), cubic spline collocation.
Derivatives of the discretised problem are computed in three ways:
  (1) response formulas  (I-K) h^[n] = sum_i binom(n,i) K^[i] h^[n-i],  K^[i] from complex steps,
  (2) the complex step derivative of the discretised fixed point (first order),
  (3) central differences of eps -> h_eps with Richardson extrapolation.
The paper uses part (3) (rows "differences" of Tables 10.1 and 10.2) and, in Appendix E.1, the values of part (1)
with differenced operators; the values with exact operator derivatives come from exact_resp.py.  Non-rigorous numerics."""
import numpy as np, json, sys, time
from numpy.polynomial import chebyshev as C
from lorenzmap2 import Model, Colloc3

m = json.load(open('../model/model.json'))
cf = np.array([float(x) for x in m['f_cheb']]); cr = np.array([float(x) for x in m['r_cheb']]); cz = np.array([float(x) for x in m['Z_cheb']])
LU = (-11 + np.sqrt(1201.0)) / 2; AL = (8 / 3) / LU; CL = 1 / LU
ETA = 1e-30

def model(fam, e):
    if fam == 'A': return Model(cf * (1 - e), AL, cr, CL, cz)
    return Model(cf, AL + e, cr, CL, cz)

def opder(fam, N, phi, dl=5e-4):
    """K^(1) phi, K^(2) phi, K^(3) phi at eps = 0 (complex step + central differences, Richardson)"""
    def Kc(e): return Colloc3(model(fam, e + 1j * ETA), N).K(phi.astype(complex)).imag / ETA
    out = {}
    K1 = Kc(0.0)
    res2 = {}; res3 = {}
    for d in (2 * dl, dl):
        Kp, Km = Kc(d), Kc(-d)
        res2[d] = (Kp - Km) / (2 * d)
        res3[d] = (Kp - 2 * K1 + Km) / d ** 2
    K2 = (4 * res2[dl] - res2[2 * dl]) / 3
    K3 = (4 * res3[dl] - res3[2 * dl]) / 3
    return K1, K2, K3

def fun_derivs(fun_of_eps, dl=1e-4):
    """first three eps-derivatives at 0 of a function eps -> F_eps (callable in s), complex step + differences"""
    def F1(e): return lambda s: fun_of_eps(e + 1j * ETA)(s).imag / ETA
    d1 = F1(0.0)
    d2 = lambda s: (F1(dl)(s) - F1(-dl)(s)) / (2 * dl)
    d3 = lambda s: (F1(dl)(s) - 2 * F1(0.0)(s) + F1(-dl)(s)) / dl ** 2
    return d1, d2, d3

def quotient_derivs(l, r):
    """derivatives up to order 3 of l/r from those of l and r (lists of length 4)"""
    q0 = l[0] / r[0]
    q1 = (l[1] - q0 * r[1]) / r[0]
    q2 = (l[2] - 2 * q1 * r[1] - q0 * r[2]) / r[0]
    q3 = (l[3] - 3 * q2 * r[1] - 3 * q1 * r[2] - q0 * r[3]) / r[0]
    return [q0, q1, q2, q3]

levels = [int(x) for x in sys.argv[1:]] or [2048, 4096, 8192]
out = {'levels': {}}
store = {}
for N in levels:
    t0 = time.time()
    M0 = model('A', 0.0); P = Colloc3(M0, N); h0 = P.density().real
    base = dict(lam=P.integrate(M0.logdf, h0).real, rbar=P.integrate(M0.r, h0).real)
    base['Lam'] = base['lam'] / base['rbar']
    rec = {'base': base}
    for fam in ['A', 'B']:
        K1h0, K2h0, K3h0 = opder(fam, N, h0)
        # response formula, first order (spline derivative of L(v h0)) and complex step
        if fam == 'A': vf = lambda s: -M0.G(s ** AL)
        else: vf = lambda s: M0.G1(s ** AL) * s ** AL * np.log(s ** AL) / AL
        hf = P.resolvent(P.Ldot_h(h0, vf), h0).real
        Mc = model(fam, 1j * ETA); Pc = Colloc3(Mc, N); hcs = Pc.density().imag / ETA
        h1 = P.resolvent(K1h0, h0).real                      # equals hcs up to rounding
        K1h1, K2h1, _ = opder(fam, N, h1)
        h2 = P.resolvent(K2h0 + 2 * K1h1, h0).real
        K1h2, _, _ = opder(fam, N, h2)
        h3 = P.resolvent(K3h0 + 3 * K2h1 + 3 * K1h2, h0).real
        lf = fun_derivs(lambda e: (lambda s: model(fam, e).logdf(s)))
        rf = fun_derivs(lambda e: (lambda s: model(fam, e).r(s)))
        hs = [h0, h1, h2, h3]
        binom = [[1], [1, 1], [1, 2, 1], [1, 3, 3, 1]]
        lam_d = [sum(binom[n][j] * P.integrate([M0.logdf, lf[0], lf[1], lf[2]][n - j], hs[j]).real for j in range(n + 1)) for n in range(4)]
        rb_d = [sum(binom[n][j] * P.integrate([M0.r, rf[0], rf[1], rf[2]][n - j], hs[j]).real for j in range(n + 1)) for n in range(4)]
        Lam_d = quotient_derivs(lam_d, rb_d)
        rec[fam] = dict(L1_h1=P.L1norm(h1), L1_h2=P.L1norm(h2), L1_h3=P.L1norm(h3),
                        L1_hf_minus_h1=P.L1norm(hf - h1), L1_hcs_minus_h1=P.L1norm(hcs - h1),
                        lam=lam_d, rbar=rb_d, Lam=Lam_d)
        store[(N, fam)] = [h0, h1, h2, h3, hf, hcs]
        print("N=%5d %s |h1|=%.8f |h2|=%.6f |h3|=%.3f |hf-h1|=%.2e |hcs-h1|=%.2e  lam' %.10f lam'' %.7f lam''' %.3f  Lam' %.10f Lam'' %.7f Lam''' %.3f" %
              (N, fam, rec[fam]['L1_h1'], rec[fam]['L1_h2'], rec[fam]['L1_h3'], rec[fam]['L1_hf_minus_h1'], rec[fam]['L1_hcs_minus_h1'],
               lam_d[1], lam_d[2], lam_d[3], Lam_d[1], Lam_d[2], Lam_d[3]), flush=True)
    store[(N, 'h0')] = h0
    out['levels'][str(N)] = rec
    print("  N=%d  lam=%.13f rbar=%.13f Lam=%.13f  %.1fs" % (N, base['lam'], base['rbar'], base['Lam'], time.time() - t0), flush=True)

conv = {}
for a, b in zip(levels[:-1], levels[1:]):
    Pa = Colloc3(model('A', 0.0), a)
    for fam in ['A', 'B']:
        for j, nm in enumerate(['h0', 'h1', 'h2', 'h3']):
            u = store[(a, fam)][j]; v = store[(b, fam)][j][::b // a]
            conv['%s_%s_%d' % (fam, nm, a)] = Pa.L1norm(u - v)
out['conv'] = conv
for k, v in conv.items(): print(k, '%.3e' % v)

# finite differences at the finest level
NF = levels[-1]; P = Colloc3(model('A', 0.0), NF); h0 = store[(NF, 'h0')]
fdout = {}
for fam in ['A', 'B']:
    h0_, h1, h2, h3, hf, hcs = store[(NF, fam)]
    H = {}; V = {}
    deltas = [2e-3, 1e-3, 5e-4]
    for dl in deltas:
        for k in (-2, -1, 1, 2):
            Mx = model(fam, k * dl); Px = Colloc3(Mx, NF); hx = Px.density().real
            H[(dl, k)] = hx; V[(dl, k)] = (Px.integrate(Mx.logdf, hx).real, Px.integrate(Mx.r, hx).real)
    base = out['levels'][str(NF)]['base']
    def fd(F, F0, dl):
        d1 = (F[(dl, 1)] - F[(dl, -1)]) / (2 * dl)
        d2 = (F[(dl, 1)] - 2 * F0 + F[(dl, -1)]) / dl ** 2
        d3 = (F[(dl, 2)] - 2 * F[(dl, 1)] + 2 * F[(dl, -1)] - F[(dl, -2)]) / (2 * dl ** 3)
        return d1, d2, d3
    rec = {}
    lamF = {kk: V[kk][0] for kk in V}; LamF = {kk: V[kk][0] / V[kk][1] for kk in V}
    for dl in deltas:
        D1, D2, D3 = fd(H, h0, dl)
        l1, l2, l3 = fd(lamF, base['lam'], dl); L1, L2, L3 = fd(LamF, base['Lam'], dl)
        rec[str(dl)] = dict(e1=P.L1norm(D1 - h1), e2=P.L1norm(D2 - h2), e3=P.L1norm(D3 - h3),
                            dlam=l1, d2lam=l2, d3lam=l3, dLam=L1, d2Lam=L2, d3Lam=L3, _D=(D1, D2, D3))
    a, b = rec['0.001'], rec['0.0005']
    R = [(4 * b['_D'][i] - a['_D'][i]) / 3 for i in range(3)]
    rec['rich'] = dict(e1=P.L1norm(R[0] - h1), e2=P.L1norm(R[1] - h2), e3=P.L1norm(R[2] - h3),
                       **{k: (4 * b[k] - a[k]) / 3 for k in ['dlam', 'd2lam', 'd3lam', 'dLam', 'd2Lam', 'd3Lam']})
    for k in rec: rec[k].pop('_D', None)
    fdout[fam] = rec
    for k, v in rec.items(): print(fam, k, {kk: ('%.3e' % vv if abs(vv) < 1e-2 else '%.9g' % vv) for kk, vv in v.items()}, flush=True)
out['fd'] = fdout; out['NF'] = NF
json.dump(out, open('../splines_results/resp3.json', 'w'), indent=1)
print('done')
