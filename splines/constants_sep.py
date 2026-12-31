"""Certified a priori bounds for ||h^(k)||_1, k = 2, 3, 4, for f_L, from the certified constants of constants.json
and the certified bound Var(h) <= 2.33162 of the companion paper (interval arithmetic, outward rounding).
(a) one norm for all lower terms:   ||h^(k)||_1 <= C_k ||h^(k-1)||_1 / (1 - Theta^k);
(b) separate norms:  ||h^(k)||_1 <= ( sum_{i=1}^{k-1} sup|P_{k,i}/g| ||h^(i)||_1 + ||P_{k,0}/g||_{L^1(I)} sup h ) / (1 - Theta^k).
Also: gain of the iterates, sum_n sup g_n^k against 1/(1 - Theta^k) (floating point)."""
import json, re, numpy as np
from mpmath import iv, mpf
import mpmath
iv.prec = 80; mpmath.mp.prec = 80
c = json.load(open('../splines_results/constants.json'))
up = lambda s: iv.mpf(re.findall(r'[-0-9.e]+', s)[-1])                   # upper end point, as a decimal string enclosed again
T = up(c['Theta_up']); Vh = iv.mpf('2.33162'); sup_h = Vh / 2
one = {1: Vh}; sep = {1: Vh}
for k in (2, 3, 4):
    den = 1 - T ** k
    one[k] = iv.mpf((up(c['C%d' % k]) * one[k - 1] / den).b)
    s = 2 * up(c['int_P%d0_over_g_0to1' % k]) * sup_h
    for i in range(1, k): s = s + up(c['sup_P%d%d_over_g' % (k, i)]) * sep[i]
    sep[k] = iv.mpf((s / den).b)
out = {'one': {k: float(one[k].b) for k in one}, 'sep': {k: float(sep[k].b) for k in sep}, 'factor': {k: float((T ** k).b) for k in (1, 2, 3, 4)}}
# floating point: sup over the branches of g_n = 1/(f^n)' is attained along the orbit of 1 for the first steps
from resp3_common import model
M = model('A', 0.0); s = np.linspace(1e-7, 1, 400001); L = np.zeros_like(s); y = s.copy(); sg = np.ones_like(s); sups = []
for n in range(200):
    L -= np.log(1 / M.gpos(np.abs(y))); sups.append(np.exp(L.max())); v = M.fpos(np.abs(y)); y = np.where(y > 0, v, -v); y = np.where(np.abs(y) < 1e-12, 1e-12, y)
out['iterate_gain'] = {k: float((1 / (1 - float(T.b) ** k)) / (1 + sum(q ** k for q in sups))) for k in (2, 3, 4)}
json.dump(out, open('../splines_results/constants_sep.json', 'w'), indent=1); print(json.dumps(out, indent=1))
