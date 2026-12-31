"""The size in L^1 of the differences of order k+1 in the parameter, E(delta) = |sum_i (-1)^i binom(k+1,i) h_{i delta}|_1,
for odd Lorenz maps with G(u) = a u + c u^m along the family c (1 + eps), and two predictions:
 P(delta): the same difference of the explicit singular part  sum_n c_n(eps) [ (y_n(eps)-y)_+^beta + (y+y_n(eps))_+^beta ],
 S:        the coefficient of the logarithm if the terms acted independently, S = 2 kappa |K|^(1/alpha) J / lam1."""
import sys, os, json, time, numpy as np
from math import comb, ceil, log
from flmodel import *
from scipy.integrate import quad
CASES = [('0.3', '0.6', '1.2', 4), ('0.4', '0.6', '1.2', 3), ('0.55', '0.5', '1.3', 3), ('0.65', '0.6', '1.15', 2), ('0.8', '0.9', '0.8', 2), ('0.9', '1.0', '0.7', 2)]

def fam(al, a, c, m, e): return power_family([[(LD(a), 1), (LD(c) * (1 + LD(e)), m)], [(LD(c), m)]], [LD(al)])
def Jconst(beta, m):
    f = lambda x: abs(sum((-1) ** i * comb(m, i) * max(i - x, 0.0) ** beta for i in range(m + 1)))
    tot = sum(quad(f, j, j + 1, limit=400, epsabs=1e-12)[0] for j in range(-1, m)) + sum(quad(f, -2.0 ** (q + 1), -2.0 ** q, limit=400)[0] for q in range(0, 6))
    lead = abs(np.prod([beta - j for j in range(m)])); return tot + lead * 64.0 ** (beta - m + 1) / (m - 1 - beta)

def run(al, a, c, m, deltas, P=10, dmax=1e13, log_=print):
    ia = 1 / float(al); beta = ia - 1; k = ceil(ia - 1e-12) - 1; K1 = k + 1
    def dens(e):
        M = OrbitMesh(fam(al, a, c, m, e), D=0, P=P, dmax=dmax, nmax=120); M.solve(tol=3e-16, maxit=300); h0 = float(M.evaluate(M.H, [0.0])[0, 0])
        kap = h0 / float(LD(al) * LD(a) ** (1 / LD(al))); M.sing = [(q[1], kap * float(q[2]) ** (-ia)) for q in M.orbit[1:]]; return M
    M0 = dens(0); O = M0.orbit; kap = float(M0.sing[0][1]) * float(O[1][2]) ** ia; Kst = float(O[-1][3] / O[-1][2]); lam1 = log(float(O[-1][2])) / O[-1][0]; J = Jconst(beta, K1); S = 2 * kap * abs(Kst) ** ia * J / lam1
    E, Pq = [], []
    for d in deltas:
        Ms = [M0] + [dens(i * LD(d)) for i in range(1, K1 + 1)]; E.append(l1_combination([((-1) ** i * comb(K1, i), Ms[i], Ms[i].H[0]) for i in range(K1 + 1)], ng=8, nsub=10))
        x, w, b = quadrature(Ms, 8); X = x.ravel(); tot = np.zeros(X.size)
        for i in range(K1 + 1):
            for y, cn in Ms[i].sing:
                tot += (-1) ** i * comb(K1, i) * cn * (np.asarray(np.maximum(y - X, 0), float) ** beta + np.asarray(np.maximum(X + y, 0), float) ** beta)
        Pq.append(2 * float(np.sum(np.abs(tot) * w.ravel())))
    return dict(alpha=float(al), a=float(a), c=float(c), m=m, k=k, beta=beta, kappa=kap, K=Kst, lam1=lam1, J=J, S=S, deltas=[float(d) for d in deltas], E=E, P=Pq, nodes=M0.Nn, norb=len(O) - 1)
