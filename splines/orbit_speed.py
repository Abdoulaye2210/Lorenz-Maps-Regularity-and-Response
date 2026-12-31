"""The orbit y_n = f^n(1) of f_L, its speed d y_n / d eps along the families (A) and (B) (complex step),
the derivative (f^n)'(1), the amplitude c_n = kappa / ((f^n)'(1))^(1/alpha) of Proposition 2.2, the weight
w_n = c_n |d y_n / d eps|^(1/alpha) of Appendix E.2, and the ratio |d y_n / d eps| / (f^n)'(1), whose limit is |K_*|.
Floating point.  Each row of orbit_speed.json is [n, y_n, d y_n / d eps, (f^n)'(1), c_n, w_n, ratio]."""
import numpy as np, json, sys
from resp3_common import cf, AL
from numpy.polynomial import chebyshev as Cc
E = json.load(open('../splines_results/endpoint.json')); kap = E['kappa']
def fmap(y, eps, fam):
    a = AL if fam == 'A' else AL + eps
    s = y if y.real > 0 else -y; u = s ** a; G = u * Cc.chebval(2 * u - 1, cf)
    if fam == 'A': G = (1 - eps) * G
    return -1 + G if y.real > 0 else 1 - G
def dfdy(y):
    s = abs(y); u = s ** AL
    dS = Cc.chebval(2 * u - 1, Cc.chebder(cf))
    Gp = Cc.chebval(2 * u - 1, cf) + 2 * u * dS
    return Gp * AL * s ** (AL - 1)
H = 1e-30
out = {}
for fam in 'AB':
    yy = 1.0 + 0j          # y_n(i H): complex step in eps
    yv = 1.0; Dn = 1.0     # y_n(0) and (f^n)'(1) = prod_{j<n} f'(y_j), y_0 = 1 (left derivative at 1)
    res = []
    for n in range(1, 28):
        Dn *= dfdy(yv); yv = fmap(yv, 0.0, fam); yy = fmap(yy, 1j * H, fam)
        sp = yy.imag / H
        c_n = kap / Dn ** (1 / AL)
        res.append([n, yv, sp, Dn, c_n, c_n * abs(sp) ** (1 / AL), abs(sp) / Dn])
    out[fam] = res
    for r in res:
        if r[0] in (1, 2, 3, 4, 5, 10, 15, 20, 24, 25, 26, 27):
            print(fam, "n=%2d y_n=% .5f dy/deps=% .4e (f^n)'(1)=%.4e c_n=%.4e w_n=%.4e ratio=%.4f" % tuple(r))
    K = np.mean([r[6] for r in res[23:]])
    print(fam, 'K = %.2f (mean of the ratio for n = 24..27), kappa K^(1/alpha) = %.3g' % (K, kap * K ** (1 / AL)))
json.dump(out, open('../splines_results/orbit_speed.json', 'w'), indent=1)
