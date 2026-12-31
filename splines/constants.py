"""Certified upper bounds for the constants of the Lasota-Yorke inequalities of f_L
(interval arithmetic with outward rounding, mpmath.iv).

For P_{k,i} the coefficients of D^k(g phi) = sum_i P_{k,i} phi^{(i)}, D = g d/ds, one has
P_{k,i}/g = u^{i/alpha - k} Psi_{k,i}(u),  u = s^alpha,  Psi_{k,i} = alpha G'(u) Gamma_{k,i}(u),
with Gamma_{0,0} = 1/(alpha G'),  Gamma_{j+1,i} = Gamma_{0,0} (c_{j,i} Gamma_{j,i} + alpha u Gamma_{j,i}' + Gamma_{j,i-1}),
c_{j,i} = 1 - (j+1) alpha + i.
"""
import json, sys, time
from fractions import Fraction
import sympy as sp
import mpmath
from mpmath import iv, mpf
iv.prec = 80; mpmath.mp.prec = 80

m = json.load(open('../model/model.json'))
cf = [Fraction(x) for x in m['f_cheb']]                 # exact decimal coefficients

def chebder_exact(c):
    n = len(c) - 1
    if n == 0: return [Fraction(0)]
    d = [Fraction(0)] * n
    for j in range(n, 0, -1):
        d[j - 1] = 2 * j * c[j] + (d[j + 1] if j + 1 < n else 0)
    d[0] /= 2
    return d

S = [cf]
for _ in range(7): S.append(chebder_exact(S[-1]))
def I(fr): return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)
Siv = [[I(c) for c in s] for s in S]
Sabs = [I(sum((abs(c) for c in s), Fraction(0))) for s in S]   # sup |S^{(m)}| on [-1,1], |T_k| <= 1

def cheb_point(coef, x):
    b1 = iv.mpf(0); b2 = iv.mpf(0)
    for c in reversed(coef[1:]):
        b1, b2 = c + 2 * x * b1 - b2, b1
    return coef[0] + x * b1 - b2

def S_enc(mo, xa, xb):
    """enclosure of S^{(mo)} on [xa, xb] by the mean value form"""
    x0 = (xa + xb) / 2; r = (xb - xa) / 2
    v = cheb_point(Siv[mo], iv.mpf(x0))
    return v + iv.mpf([-1, 1]) * iv.mpf(r) * Sabs[mo + 1]

def G_enc(mo, ua, ub):
    """enclosure of G^{(mo)} on [ua, ub], G(u) = u S(2u-1), mo >= 1"""
    xa, xb = 2 * ua - 1, 2 * ub - 1; U = iv.mpf([ua, ub])
    return 2 ** mo * U * S_enc(mo, xa, xb) + mo * 2 ** (mo - 1) * S_enc(mo - 1, xa, xb)

# symbolic recursion
u, a = sp.symbols('u a', positive=True)
Gf = sp.Function('G')
Gam = {(0, 0): 1 / (a * sp.diff(Gf(u), u))}
KMAX = 4
for j in range(KMAX):
    for i in range(j + 2):
        cji = 1 - (j + 1) * a + i
        t = 0
        if (j, i) in Gam: t += cji * Gam[(j, i)] + a * u * sp.diff(Gam[(j, i)], u)
        if (j, i - 1) in Gam: t += Gam[(j, i - 1)]
        Gam[(j + 1, i)] = Gam[(0, 0)] * t
dsym = sp.symbols('d1:7')
def to_fun(expr):
    e = expr
    for mo in range(6, 0, -1): e = e.subs(sp.Derivative(Gf(u), (u, mo)), dsym[mo - 1])
    e = sp.together(e)
    f = sp.lambdify((u, a) + dsym, e, modules=[{'mpf': iv.mpf}, 'mpmath'])
    f._src = sp.pycode(e)
    return f
Psi = {(k, i): to_fun(a * sp.diff(Gf(u), u) * Gam[(k, i)]) for k in range(1, KMAX + 1) for i in range(k)}
print('symbolic recursion done', flush=True)
for kk in [(1,0),(2,0),(2,1)]: print(kk, Psi[kk]._src[:300])

LU = (-11 + mpmath.sqrt(1201)) / 2; alpha = (mpf(8) / 3) / LU
A = iv.mpf([alpha, alpha])                       # alpha is a fixed real number; enclose its 80-bit value
A = iv.mpf(8) / 3 / ((iv.mpf(-11) + iv.sqrt(iv.mpf(1201))) / 2)
NC = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
res = {}
supP = {(k, i): iv.mpf(0) for k in range(1, KMAX + 1) for i in range(1, k)}
intP0 = {k: iv.mpf(0) for k in range(1, KMAX + 1)}
cells = []
t0 = time.time()
for c in range(NC):
    ua = mpf(c) / NC; ub = mpf(c + 1) / NC
    d = [G_enc(mo, ua, ub) for mo in range(1, 7)]
    U = iv.mpf([ua, ub])
    cell = {}
    for k in range(1, KMAX + 1):
        for i in range(k):
            val = abs(Psi[(k, i)](U, A, *d))
            cell[(k, i)] = val
            if i >= 1:
                e = iv.mpf(i) / A - k
                w = iv.mpf(ub) ** e                   # u^e increasing, bound at ub
                supP[(k, i)] = iv.mpf([0, max(supP[(k, i)].b, (w * val).b)])
            else:
                e = iv.mpf(1) / A - 1 - k
                integ = (iv.mpf(ub) ** (e + 1) - (iv.mpf(ua) ** (e + 1) if ua > 0 else iv.mpf(0))) / (e + 1) / A
                intP0[k] = intP0[k] + integ * val
    cells.append((ua, ub, cell))
    if c % 512 == 0: print(c, '%.1fs' % (time.time() - t0), flush=True)

f1 = iv.mpf(['1.02873566571441', '1.02873566571442'])   # certified enclosure of f_L'(1) from the companion paper
Theta = 1 / f1
out = {'NC': NC, 'Theta_up': str(Theta.b)}
for k in range(2, KMAX + 1):
    Ck = sum((supP[(k, i)] for i in range(1, k)), iv.mpf(0)) + intP0[k]   # int over I = 2 int_0^1, times 1/2
    out['C%d' % k] = str(Ck.b)
    for i in range(1, k): out['sup_P%d%d_over_g' % (k, i)] = str(supP[(k, i)].b)
    out['int_P%d0_over_g_0to1' % k] = str(intP0[k].b)
# k = 1: theta = int_0^delta |g'| ds, C(theta) = sup_{s >= delta} |g'|, delta = u_c^(1/alpha) at cell boundaries
k1 = []
acc = iv.mpf(0)
for (ua, ub, cell) in cells:
    e = iv.mpf(1) / A - 2
    integ = (iv.mpf(ub) ** (e + 1) - (iv.mpf(ua) ** (e + 1) if ua > 0 else iv.mpf(0))) / (e + 1) / A
    acc = acc + integ * cell[(1, 0)]
    k1.append((ub, acc.b))
suffix = [mpf(0)] * (len(cells) + 1)
for j in range(len(cells) - 1, -1, -1):
    ua = cells[j][0]
    v = ((iv.mpf(1) / iv.mpf(ua)) * cells[j][2][(1, 0)]).b if ua > 0 else mpf('inf')
    suffix[j] = max(suffix[j + 1], v)
supg = [suffix[idx + 1] for idx in range(len(cells))]
choices = []
for idx in [NC // 256 - 1, NC // 128 - 1, NC // 64 - 1, NC // 32 - 1, NC // 16 - 1, NC // 8 - 1]:
    ub, th = k1[idx]
    choices.append({'u_delta': str(ub), 'theta': str(th), 'C1': str(supg[idx])})
out['k1'] = choices
json.dump(out, open('../splines_results/constants.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
