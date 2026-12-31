"""The models at rho = 27.5, 27.75, 28, 28.25, 28.5 (Section 10.7): least squares fits of the computed quotient map,
roof and integral of z by Chebyshev expansions, and the family obtained by interpolating the coefficients with
polynomials of degree four in rho.  Used by rho3.py, rho_exact.py, rho_velocity.py."""
import numpy as np
from numpy.polynomial import chebyshev as C
from lorenzmap2 import Model
Qd = '../data/quotient/'
RH = np.array([27.5, 27.75, 28.0, 28.25, 28.5])
FILES = {27.5: 'q8_27.5.txt', 27.75: 'q_27.75.txt', 28.0: 'q_28.txt', 28.25: 'q_28.25.txt', 28.5: 'q8_28.5.txt'}
lu = lambda r: (-11 + np.sqrt(81 + 40 * r)) / 2                  # unstable eigenvalue of the origin
al = lambda r: (8 / 3) / lu(r)                                   # exponent of the map


def fit(fn, r, deg=31):
    """coefficients of S, R, Z and the largest deviations from the data"""
    D = np.loadtxt(Qd + fn); s, f, rr, Z = D[:, 0], D[:, 1], D[:, 2], D[:, 3]
    u = s ** al(r); V = C.chebvander(2 * u - 1, deg)
    cf = np.linalg.lstsq(u[:, None] * V, f + 1, rcond=None)[0]
    cr = np.linalg.lstsq(V, rr + np.log(s) / lu(r), rcond=None)[0]
    cz = np.linalg.lstsq(V, Z, rcond=None)[0]
    res = (np.abs(u * (V @ cf) - 1 - f).max(), np.abs(V @ cr - np.log(s) / lu(r) - rr).max(), np.abs(V @ cz - Z).max())
    return cf, cr, cz, res


fits = {r: fit(FILES[r], r) for r in RH}


def lagr(x):
    """Lagrange basis on RH at x (x may be complex)"""
    w = []
    for i in range(5):
        p = 1.0
        for j in range(5):
            if j != i: p = p * (x - RH[j]) / (RH[i] - RH[j])
        w.append(p)
    return w


def model(r):
    """the interpolated family at the (possibly complex) parameter r"""
    w = lagr(r)
    cf, cr, cz = (sum(w[i] * fits[RH[i]][q] for i in range(5)) for q in range(3))
    return Model(cf, al(r), cr, 1 / lu(r), cz)
