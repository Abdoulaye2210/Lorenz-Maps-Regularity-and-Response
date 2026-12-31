"""Second computation of the certified constants of Table D.1, in ball arithmetic (python-flint), independent of constants.py.
Exact decimal coefficients of S; G'(u) is expanded at the midpoint of each cell by an exact Taylor shift, and the functions
Gamma_{j,i} of Lemma 3.2 are computed as truncated power series with ball coefficients, so that no derivative is formed symbolically.
   python3 check_constants.py [number of cells]"""
import json, sys
from fractions import Fraction
from flint import arb, arb_poly, arb_series, fmpq, fmpq_poly, ctx
ctx.prec = 160; ctx.cap = 6; K = 4; NC = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
M = json.load(open('../model/model.json')); q = lambda s: fmpq(Fraction(s).numerator, Fraction(s).denominator)
x = fmpq_poly([-1, 2]); T0, T1 = fmpq_poly([1]), x; S = fmpq_poly([0])
for c in M['f_cheb']: S += q(c)*T0; T0, T1 = T1, 2*x*T1-T0
G1 = arb_poly((fmpq_poly([0, 1])*S).derivative()); al = arb(16)/3/(arb(1201).sqrt()-11)
up = lambda z: z.abs_upper() if hasattr(z, 'abs_upper') else abs(z).upper()
sup = {(k, i): arb(0) for k in range(2, K+1) for i in range(1, k)}; integral = {k: arb(0) for k in range(2, K+1)}; v8 = arb(0); C8 = arb(0); gsup = arb(0)
for c in range(NC):
    m = arb(2*c+1)/(2*NC); r = arb(1)/(2*NC); ball = arb(0, r); p = G1(arb_poly([m, 1])); co = []          # G'(m+y) = p(y)
    for l in range(K+2): co.append(p(ball)); p = p.derivative()*(arb(1)/(l+1))
    g1 = arb_series(co); u = arb_series([m+ball, 1]); ub = arb(c+1)/NC; ua = arb(c)/NC
    Gam = {(0, 0): 1/(al*g1)}; g00 = Gam[(0, 0)]
    for j in range(K):
        for i in range(j+2):
            t = arb_series([0])
            if (j, i) in Gam: t += (1-(j+1)*al+i)*Gam[(j, i)]+al*u*Gam[(j, i)].derivative()
            if (j, i-1) in Gam: t += Gam[(j, i-1)]
            Gam[(j+1, i)] = g00*t
    psi = {key: up((al*g1*z)[0]) for key, z in Gam.items() if key[0] > 0}
    for k, i in sup: sup[(k, i)] = max(sup[(k, i)], up(ub**(arb(i)/al-k)*psi[(k, i)]), key=lambda z: float(z))
    for k in integral: e = 1/al-k; integral[k] += (ub**e-(ua**e if c else 0))/(e*al)*psi[(k, 0)]
    e = 1/al-1
    if c+1 <= NC//8: v8 += (ub**e-(ua**e if c else 0))/(e*al)*psi[(1, 0)]                                    # int_0^delta |g'| ds, delta^alpha = 1/8
    else: C8 = max(C8, up(psi[(1, 0)]/ua), key=lambda z: float(z))                                            # |g'| = |Psi_{1,0}|/u
    gsup = max(gsup, up(ub**e/(al*g1[0])), key=lambda z: float(z))
f1 = al*G1(arb(1)); Th = 1/f1; C = {k: sum((sup[(k, i)] for i in range(1, k)), arb(0))+integral[k] for k in integral}
old = json.load(open('../splines_results/constants.json')); num = lambda s: float(str(s).strip('[]').split(',')[-1])
print('cells', NC, ' Theta =', Th.str(18), '  bound for sup g over all cells', gsup.str(8))
rows = [('C%d' % k, C[k]) for k in C]+[('sup_P%d%d_over_g' % k, sup[k]) for k in sup]+[('int_P%d0_over_g_0to1' % k, integral[k]) for k in integral]+[('C_1(delta), u=1/8', C8), ('vartheta, u=1/8', v8)]
for name, z in rows:
    o = num(old[name]) if name in old else num(old['k1'][-1]['C1' if name[0] == 'C' else 'theta']); print('%-24s second program <= %.8g   constants.py <= %.8g' % (name, float(z.upper()), o))
Vh = arb('2.33162'); one, sep = {1: Vh}, {1: Vh}
for k in (2, 3, 4):
    one[k] = C[k]*one[k-1]/(1-Th**k); sep[k] = (sum((sup[(k, i)]*sep[i] for i in range(1, k)), arb(0))+2*integral[k]*Vh/2)/(1-Th**k)
    print('k=%d: ||h^(k)||_1 <= %.5g (3.8), %.5g (3.7)' % (k, float(sep[k].upper()), float(one[k].upper())))
# the constant kappa = h(0)/(alpha G'(0)^(1/alpha)) of the endpoint law; |h(0)-w(0)| <= V(h-w)/2 with the certified bound for V(h-w) of the companion paper
import math, numpy as np
W = np.fromfile('../data/density/w_1048576.bin'); N = len(W)-1; s = math.fsum(W); w0 = arb(float(W[N//2]))/(arb(s, abs(s)*2e-16)*2/N); V = arb(num(json.load(open('../data/density/certified.json'))['Vdiff'])*(1+1e-14))
h0 = w0+arb(0, float((V/2).upper())*(1+1e-14)); G10 = G1(arb(0)); kap = h0/(al*G10**(1/al)); print("G'(0) =", G10.str(16), " f_L'(1) =", f1.str(16), ' w(0) =', w0.str(10), ' kappa in [%.6f, %.6f]' % (float(kap.lower())-1e-9, float(kap.upper())+1e-9))
json.dump(dict(cells=NC, Theta=Th.str(20), kappa=[float(kap.lower())-1e-9, float(kap.upper())+1e-9], **{name: float(z.upper())*(1+1e-14) for name, z in rows}, sep={k: float(sep[k].upper())*(1+1e-14) for k in sep}, one={k: float(one[k].upper())*(1+1e-14) for k in one}), open('../splines_results/check_constants.json', 'w'), indent=1)
