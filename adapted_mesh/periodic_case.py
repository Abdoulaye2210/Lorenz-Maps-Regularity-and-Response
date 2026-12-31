"""Odd Lorenz maps G(u) = a u + c u^m for which f(1) = p and f(p) = -p, so that the orbit of 1 falls on the symmetric
periodic orbit {p, -p}; exact coefficient S_* of delta^(1/alpha) log(1/delta) in E(delta) for these maps."""
import numpy as np
from math import comb, ceil, log
from orbitmesh import LD

def find_c(al, a, m, lo, hi):
    """c with f_c(1) = p, f_c(p) = -p, by bisection between lo and hi (extended precision)"""
    al, a = LD(al), LD(a); F = lambda c: (lambda p: a * p ** al + c * p ** (m * al) - 1 + p)(a + c - 1)
    lo, hi = LD(lo), LD(hi); s = F(lo) > 0; assert s != (F(hi) > 0)
    for _ in range(100):
        mid = (lo + hi) / 2
        if (F(mid) > 0) == s: lo = mid
        else: hi = mid
    return (lo + hi) / 2

def e_sigma(x, beta, K1, sg):
    """sum_i (-1)^i binom(K1,i) (sg i - x)_+^beta, with the expansion for x -> -infinity"""
    x = np.asarray(x, float); out = np.zeros_like(x); far = x < -300.0; y = x[~far]
    out[~far] = sum((-1) ** i * comb(K1, i) * np.maximum(sg * i - y, 0.0) ** beta for i in range(K1 + 1))
    z = -x[far]; c = np.prod([beta - j for j in range(K1)]); b1 = beta - K1
    out[far] = (-1) ** K1 * sg ** K1 * c * z ** b1 * (1 + sg * K1 / 2 * b1 / z + K1 * (3 * K1 + 1) / 24 * b1 * (b1 - 1) / z ** 2); return out

def mean_A(beta, K1, Lam, sg, nq=4000, tol=1e-9):
    """(1/period) int |F(v)| dv, F(v) = sum_n (e^v/r_n) e_sg((-1)^n e^v/r_n), r_n = Lam^n, n in Z"""
    L = log(Lam); up = int(np.ceil(log(1 / tol) / L)) + 3; dn = int(np.ceil(log(1 / tol) / (L * (K1 - 1 - beta + 1e-9)))) + 3
    v = (np.arange(nq) + 0.5) / nq * 2 * L; F = np.zeros(nq)
    for n in range(-dn, up + 1): q = np.exp(v - n * L); F += q * e_sigma((1 if n % 2 == 0 else -1) * q, beta, K1, sg)
    return float(np.mean(np.abs(F)))


# the parameters c with f_c(f_c(1)) = p and f_c(p) = -p for the six maps of Table 10.3
PER = {'0.3': '1.123706571303705', '0.4': '1.138887160068822', '0.55': '1.320966302627813', '0.65': '1.180773141974629', '0.8': '0.900871132137331', '0.9': '0.817066170077477'}


def refine(al, a, m, c0):
    """c near c0 with f_c(f_c(1)) = p, f_c(p) = -p, and p, in extended precision (bisection)"""
    al, a = LD(al), LD(a)
    def pf(c):
        lo, hi = LD(1e-6), LD(1)
        for _ in range(90):
            mid = (lo + hi) / 2
            if a * mid ** al + c * mid ** (m * al) - 1 + mid > 0: hi = mid
            else: lo = mid
        return (lo + hi) / 2
    def f(c): y = a + c - 1; return a * y ** al + c * y ** (m * al) - 1 - pf(c)
    lo, hi = LD(c0) - LD('1e-9'), LD(c0) + LD('1e-9'); s = f(lo) > 0; assert s != (f(hi) > 0)
    for _ in range(60):
        mid = (lo + hi) / 2
        if (f(mid) > 0) == s: lo = mid
        else: hi = mid
    c = (lo + hi) / 2; return c, pf(c)
