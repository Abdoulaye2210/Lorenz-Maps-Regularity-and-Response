"""Symbolic and numerical tests of formulas in the proofs of the paper (python3 check_formulas.py; sympy and mpmath; a few seconds).
The tests are a check against misprints. No proof uses them."""
import mpmath as mp, sympy as sp
mp.mp.dps = 30; bad = []
def ok(name, good, val=''):
    print('ok  ' if good else 'FAIL', name, val)
    if not good: bad.append(name)
# Section 7: A_b Gamma(-b) = int_0^infinity (1-exp(-t))^(k+1) t^(-b-1) dt, where A_b is the sum in the proof of Theorem D(iv)
for k in (1, 2, 3, 4):
    for b in (k-0.4, k+0.3):
        A = mp.fsum((-1)**i*mp.binomial(k+1, i)*mp.mpf(i)**b for i in range(1, k+2)); R = mp.quad(lambda t: (1-mp.exp(-t))**(k+1)*t**(-b-1), [0, 1, 5, 20, 100, 1000, mp.inf])
        ok('A_b, k = %d, b = %.1f' % (k, b), abs(A*mp.gamma(-b)/R-1) < 1e-10 and R > 0)
# Section 6.2: the operators D = g d/ds and fD = d/dzeta - v D commute, and the formulas for the derivatives of the transfer operator
z, s = sp.symbols('zeta s', positive=True); f = sp.Function('f')(z, s); ph = sp.Function('phi')(s); F = sp.Function('F')(z, s)
g = 1/sp.diff(f, s); v = sp.diff(f, z); v1 = sp.diff(v, z); D = lambda u: g*sp.diff(u, s); fD = lambda u: sp.diff(u, z)-v*D(u)
for name, e in (('fD D = D fD', fD(D(F))-D(fD(F))), ('fD(g phi) = -D(g v phi)', fD(g*ph)+D(g*v*ph)), ('fD^2(g phi) = D^2(g v^2 phi) - D(g v1 phi)', fD(fD(g*ph))-D(D(g*v**2*ph))+D(g*v1*ph))):
    ok(name, sp.simplify(sp.expand(e)) == 0)
# Theorem A(iv): u^beta/(alpha G'(u)), u = G^{-1}(t), is kappa/h(0) t^beta (1 + gamma t + O(t^2))
al, G1, G2, t = sp.symbols('alpha G1 G2 t', positive=True); be = 1/al-1; u = t/G1*(1-G2/(2*G1**2)*t); E = (u/t)**be/(al*(G1+G2*u)); k0 = 1/(al*G1**(1/al)); gam = -(1+be/2)*G2/G1**2
ok('kappa and gamma of the endpoint law', sp.simplify(sp.expand_power_base(sp.simplify((sp.series(E, t, 0, 2).removeO()-k0*(1+gam*t))/k0), force=True)) == 0)
# Theorem B(i): the constant of the singular term of h^(k)
for k in range(1, 6): ok('constant in Theorem B(i), k = %d' % k, sp.simplify(al**(-(k+1))*sp.prod([1-l*al for l in range(1, k+1)])-sp.prod([be-j for j in range(k)])/al) == 0)
# Appendix C: the inverse of s -> s + d (1 - s^2)
S = lambda d, x: 2*(x-d)/(1+mp.sqrt(1-4*d*(x-d)))
ok('inverse of the change of coordinates', max(abs(S(d, x)+d*(1-S(d, x)**2)-x) for d in (-.05, .01, .03) for x in (-1, -.7, .03, .4, 1)) < 1e-14)
print('all tests passed' if not bad else 'FAILED: %s' % bad)
