"""The models at rho = 27.5, 27.75, 28, 28.25, 28.5: least squares fits of the computed quotient map, roof and integral of z
by Chebyshev expansions, and the family obtained by interpolating the coefficients by polynomials of degree four in rho."""
import pathlib, numpy as np
from numpy.polynomial import chebyshev as C, polynomial as Pol
from orbitmesh import *
Qd = str(pathlib.Path(__file__).resolve().parent.parent/'data/quotient') + '/'
RH = [27.5, 27.75, 28.0, 28.25, 28.5]
FILES = {27.5: 'q8_27.5.txt', 27.75: 'q_27.75.txt', 28.0: 'q_28.txt', 28.25: 'q_28.25.txt', 28.5: 'q8_28.5.txt'}
lu = lambda r: (-11 + np.sqrt(81 + 40 * r)) / 2
al = lambda r: (8 / 3) / lu(r)

def fit(fn, r, deg=31):
    D = np.loadtxt(Qd + fn); s, f, rr, Z = D[:, 0], D[:, 1], D[:, 2], D[:, 3]; u = s ** al(r); V = C.chebvander(2 * u - 1, deg)
    cf = np.linalg.lstsq(u[:, None] * V, f + 1, rcond=None)[0]; cr = np.linalg.lstsq(V, rr + np.log(s) / lu(r), rcond=None)[0]; cz = np.linalg.lstsq(V, Z, rcond=None)[0]
    return cf, cr, cz, (np.abs(u * (V @ cf) - 1 - f).max(), np.abs(V @ cr - np.log(s) / lu(r) - rr).max(), np.abs(V @ cz - Z).max())

def alpha_series(r, n=5):
    """Taylor coefficients of alpha(rho) and of 1/lambda_u(rho) at r (exact formulas, extended precision)"""
    r = LD(r); w = np.sqrt(81 + 40 * r); s = [w]                                      # w(e) = sqrt(w^2 + 40 e)
    for k in range(1, n): s.append(((LD(40) if k == 1 else LD(0)) - sum(s[i] * s[k - i] for i in range(1, k))) / (2 * w))
    l = [(s[0] - 11) / 2] + [x / 2 for x in s[1:]]; inv = [1 / l[0]]
    for k in range(1, n): inv.append(-sum(l[i] * inv[k - i] for i in range(1, k + 1)) / l[0])
    return [LD(8) / 3 * x for x in inv], inv

def interpolated(fits, r0=28.0):
    """coefficients of the interpolating quartics as Taylor coefficients around r0: lists over the order of arrays"""
    A = np.vander(np.array(RH) - r0, 5, increasing=True); out = []
    for q in range(3): out.append(list(np.linalg.solve(A, np.array([fits[r][q] for r in RH]))))
    return out
