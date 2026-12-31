"""Certified check that sup g = g(1) for f_L, where g = 1/f_L' = u^beta/(alpha G'(u)), u = s^alpha.
Interval arithmetic (mpmath.iv); same exact Chebyshev data as constants.py.
On [u1, 1] we certify d/du log g = beta/u - G''/G' > 0, so g is increasing there and sup = g(1);
on [0, u1] we certify g < g(1) cell by cell."""
import json
from fractions import Fraction
from mpmath import iv, mpf
iv.prec = 80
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
for _ in range(4): S.append(chebder_exact(S[-1]))
def I(fr): return iv.mpf(fr.numerator) / iv.mpf(fr.denominator)
Siv = [[I(c) for c in s] for s in S]
Sabs = [I(sum((abs(c) for c in s), Fraction(0))) for s in S]
def cheb_point(coef, x):
    b1 = iv.mpf(0); b2 = iv.mpf(0)
    for c in reversed(coef[1:]):
        b1, b2 = c + 2 * x * b1 - b2, b1
    return coef[0] + x * b1 - b2
def S_enc(mo, xa, xb):
    x0 = (xa + xb) / 2; r = (xb - xa) / 2
    return cheb_point(Siv[mo], iv.mpf(x0)) + iv.mpf([-1, 1]) * iv.mpf(r) * Sabs[mo + 1]
def G_enc(mo, ua, ub):
    xa, xb = 2 * ua - 1, 2 * ub - 1; U = iv.mpf([ua, ub])
    return 2 ** mo * U * S_enc(mo, xa, xb) + mo * 2 ** (mo - 1) * S_enc(mo - 1, xa, xb)
A = iv.mpf(8) / 3 / ((iv.mpf(-11) + iv.sqrt(iv.mpf(1201))) / 2)
B = 1 / A - 1
# g(1) = 1/(alpha G'(1)), G'(1) enclosed at the point u = 1
G1_at1 = 2 * S_enc(1, mpf(1), mpf(1)) + S_enc(0, mpf(1), mpf(1))
g1 = 1 / (A * G1_at1)
NC = 4096; u1 = mpf(3) / 4
ok_mono = True; ok_cells = True; worst = mpf(0)
for c in range(NC):
    ua = mpf(c) / NC; ub = mpf(c + 1) / NC
    if ua >= u1:
        d = B / iv.mpf([ua, ub]) - G_enc(2, ua, ub) / G_enc(1, ua, ub)
        if not d.a > 0: ok_mono = False; print('monotonicity not certified on', ua, ub, d)
    else:
        gb = iv.mpf(ub) ** B / (A * G_enc(1, ua, ub))
        worst = max(worst, gb.b)
        if not gb.b < g1.a: ok_cells = False; print('cell bound not below g(1) on', ua, ub, gb)
print('g(1) in', g1, ' monotone on [3/4,1]:', ok_mono, ' cells below g(1):', ok_cells, ' max cell bound %s' % worst)
json.dump({'g1': str(g1), 'monotone_on_[0.75,1]': ok_mono, 'cells_below_g1': ok_cells, 'max_cell_bound_below_0.75': str(worst)},
          open('../splines_results/certify_theta.json', 'w'), indent=1)
