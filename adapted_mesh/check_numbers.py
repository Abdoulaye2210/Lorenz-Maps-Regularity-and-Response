"""Compares the numbers quoted in the text of Section 10 and Appendices D, E and F with the stored results in data/.
usage: python check_numbers.py [paper.tex]"""
import sys, re, json, pathlib, numpy as np
HERE = pathlib.Path(__file__).resolve().parent; D = lambda n: np.load(HERE/'data'/(n + '.npz')); J = lambda n: json.load(open(HERE/'data'/(n + '.json')))
P = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent/'paper/lorenz_higher_order_response.tex'
if not P.exists(): sys.exit('This program needs the LaTeX source of the paper: python3 check_numbers.py PAPER.tex')
T = P.read_text(); mac = {}
for f in ('nums.tex', 'nums_sim.tex', 'nums_text.tex'):
    q = P.parent/f
    if q.exists(): T += q.read_text()
for f in sorted(P.parent.glob('tab_*.tex')): T += f.read_text()


def plain(t):
    """the text without its layout: a formula in the line, a display and an alignment count as the same"""
    t = re.sub(r'\\(?:begin|end)\{(?:equation|align|aligned|gather|gathered|multline)\*?\}', ' ', t)
    t = re.sub(r'\\\\(?:\[[^\]]*\])?|\\\[|\\\]|\\qquad|\\quad|\\[,;!]', ' ', t); return re.sub(r' ([.,;:)])', r'\1', re.sub(r'\s+', ' ', re.sub('[$&]', '', t)))


T = plain(T); good = bad = 0


def c(text, ok, value=None):
    """the text must occur in the paper and the condition must hold"""
    global good, bad; t = plain(text).strip()
    if t in T and bool(ok): good += 1
    else: bad += 1; print('CHECK', '(not in the paper)' if t not in T else '(value)', text[:150], '' if value is None else value)


def e(v, d=2):
    """12345 -> 1.2\\cdot10^{4}"""
    m, k = ('%.*e' % (d - 1, v)).split('e'); return r'%s\cdot10^{%d}' % (m, int(k)) if abs(int(k)) > 9 or int(k) < 0 else r'%s\cdot10^%d' % (m, int(k))


F = lambda v, d: '%.*f' % (d, v); near = lambda a, b, tol: abs(a - b) <= tol
O, N = D('orbit'), D('norms'); y, cn, vA, vB, df = O['y'], O['c'], O['ydotA'], O['ydotB'], O['df']; beta = float(O['beta']); ia = beta + 1; kap = float(O['kappa']); b3 = beta * (beta - 1) * (beta - 2); b4 = b3 * (beta - 3)
# ---- 10.1, 10.2
c(r'$\lambda=0.68019685440892$', near(N['lamA'][0], 0.68019685440892, 6e-15)); c(r'$\Lambda=0.90563255540757$', near(N['LamA'][0], 0.90563255540757, 6e-15))
H = D('hist'); c(r'differs from $h$ by at most $5.0\cdot10^{-3}$', F(1e3 * np.abs(H['H'] - H['pb']).max(), 1) == '5.0', np.abs(H['H'] - H['pb']).max()); c(r'$4\cdot10^6$ consecutive downward crossings', int(H['n']) == 4000000); c('with $50$ bins', H['c'].size == 50)
CV = J('convergence')
for q in ('lam', 'r', 'Lam', 'nu'):
    a = np.array([r[4][q] for r in CV if r[0] == 'A']); s = (a.max(0) - a.min(0)) / np.abs(a[0]); c(r'is less than $10^{-12}$ up to order two, $5\cdot10^{-11}$ at order three and $1.1\cdot10^{-5}$ at order four', s[:3].max() < 1e-12 and s[3] < 5.05e-11 and s[4] < 1.15e-5, s)
c('this gives $2499$ cells', [r[2] for r in CV if r[1] == "{'P': 10}"][0] == 2499 * 11)
# ---- 10.3
E = D('endpoint'); g = E['gj']; t = E['t']; q = (E['d'] / (E['kj'][:, None] * t ** (beta - np.arange(5)[:, None])) - 1) / t
c(r'$\gamma_j=6.97$, $9.00$, $12.69$, $21.53$ and $70.99$', [F(v, 2) for v in g] == ['6.97', '9.00', '12.69', '21.53', '70.99']); m = (t >= 9.9e-8) & (t <= 1.01e-5); c(r'For $10^{-7}\le t\le10^{-5}$ they agree with these values to $3\cdot10^{-4}$', np.abs(q[:, m] / g[:, None] - 1).max() < 3e-4)
c(r'$y_1=f_L(1)=0.98749$, $y_2=0.97457$, $y_3=0.96115$, $y_4=0.94713$, $y_5=0.93243$', [F(v, 5) for v in y[1:6]] == ['0.98749', '0.97457', '0.96115', '0.94713', '0.93243']); c(r'are $1.5864$, $1.3578$, $1.1334$, $0.9258$ and $0.7417$', [F(v, 4) for v in cn[1:6]] == ['1.5864', '1.3578', '1.1334', '0.9258', '0.7417'])
c(r"$t<t_0=1-f_L(1)=0.012515$", F(1 - y[1], 6) == "0.012515"); S = D('orbitsing'); r = S['J'] / (cn[S['n']][:, None] * b4 * S['tau'] ** (beta - 4)); c(r'differ from $1$ by at most $1.4\cdot10^{-4}$ for $10^{-8}\le\tau\le2\cdot10^{-6}$. At $\tau=10^{-3}$ they are $1.03$, $0.92$, $0.83$ and $1.07$', 1.3e-4 < np.abs(r[:, S['tau'] < 2.1e-6] - 1).max() < 1.4e-4 and [F(v, 2) for v in r[:4, -1]] == ['1.03', '0.92', '0.83', '1.07'])
c(r'the ratio is $1.06$ at $\tau=7\cdot10^{-5}$', F(r[4, np.argmin(np.abs(S['tau'] - 7e-5))], 2) == '1.06'); c(r'from $1.59$ to $1.6\cdot10^{-3}$', F(cn[1], 2) == '1.59' and F(1e3 * cn[20], 1) == '1.6')
# ---- 10.4
R = D('taylor'); eps = R['eps']; sl = lambda k, n: np.log(R[k][n][:-1] / R[k][n][1:]) / np.log(eps[:-1] / eps[1:]); r3 = lambda k: R[k][3] / eps ** 4
c(r'which is $6.20\cdot10^5$ along (A) and $7.41\cdot10^4$ along (B)', F(N['A'][3] / 24e5, 2) == '6.20' and F(N['B'][3] / 24e4, 2) == '7.41'); c(r'are $5.81\cdot10^5$ and $5.91\cdot10^5$ along (A), and $7.30\cdot10^4$ and $7.37\cdot10^4$ along (B)', [F(r3(k)[-1] / s, 2) for k, s in (('Ap', 1e5), ('Am', 1e5), ('Bp', 1e4), ('Bm', 1e4))] == ['5.81', '5.91', '7.30', '7.37'])
c(r'differ from $1$, $2$, $3$ by less than $0.004$', max(abs(sl(k, n)[-1] - n - 1) for k in ('Ap', 'Am', 'Bp', 'Bm') for n in range(3)) < 0.004); c(r'At $|\eps|=1.25\cdot10^{-3}$ the ratios are $3.5\cdot10^5$ and $4.0\cdot10^5$', F(r3('Ap')[4] / 1e5, 1) == '3.5' and F(r3('Am')[4] / 1e5, 1) == '4.0')
c(r'are $4.22$, $4.28$, $4.34$ for $\eps>0$ and $4.36$, $4.39$, $4.30$ for $\eps<0$ along (A), and between $4.27$ and $4.41$ along (B)', [F(v, 2) for v in np.r_[sl('Ap', 4)[-3:], sl('Am', 4)[-3:]]] == ['4.22', '4.28', '4.34', '4.36', '4.39', '4.30'] and [F(f(np.r_[sl('Bp', 4)[-3:-1], sl('Bm', 4)[-3:]]), 2) for f in (min, max)] == ['4.27', '4.41'])
q4 = {k: R[k][4] / eps ** ia for k in ('Ap', 'Am')}; c(r'grows from $5.0\cdot10^6$ to $1.5\cdot10^7$ for $\eps>0$ and from $5.7\cdot10^6$ to $2.0\cdot10^7$ for $\eps<0$', [F(q4['Ap'][2] / 1e6, 1), F(q4['Ap'][-1] / 1e7, 1), F(q4['Am'][2] / 1e6, 1), F(q4['Am'][-1] / 1e7, 1)] == ['5.0', '1.5', '5.7', '2.0'])
fit = {}
for k in q4: s = eps < 6e-3; X = np.column_stack([np.log(1 / eps[s]), np.ones(s.sum()), eps[s] ** (5 - ia)]); fit[k] = np.linalg.lstsq(X / q4[k][s, None], np.ones(s.sum()), rcond=None)[0][0]
c(r"gives $a_4=1.9\cdot10^6$ for $\eps>0$ and $2.8\cdot10^6$ for $\eps<0$", F(fit['Ap'] / 1e6, 1) == '1.9' and F(fit['Am'] / 1e6, 1) == '2.8', fit); K = [abs(vA[-1] / df[-1]), abs(vB[-1] / df[-1])]; w = [kap * k ** ia for k in K]; c(r'predicts $1.5\cdot10^6$ and $2.3\cdot10^6$', [F(2 * w[0] * j / 0.6801968544 / 1e6, 1) for j in (0.2859788, 0.4509201)] == ['1.5', '2.3'])
# ---- 10.5
co = lambda v, n: b3 * cn[n] * abs(v[n]) ** 3; c(r'are $1.1\cdot10^4$, $3.7\cdot10^4$, $4.2\cdot10^4$ and $2.3\cdot10^4$ for $n=5$, $10$, $15$ and $20$', [F(co(vA, n) / 1e4, 1) for n in (5, 10, 15, 20)] == ['1.1', '3.7', '4.2', '2.3']); c(r'($-3.4$, $-10.2$ and $-29.0$ for $n=10$, $15$ and $20$), and the corresponding coefficients are $86$, $375$ and $479$', [F(vB[n], 1) for n in (10, 15, 20)] == ['-3.4', '-10.2', '-29.0'] and [F(co(vB, n), 0) for n in (10, 15, 20)] == ['86', '375', '479'])
c(r'decreases from $0.9875$ to $0.0977$ for $n=1,\dots,24$, while the speed $\dot y_n$ grows in modulus from $1.99$ to $352$', F(y[1], 4) == '0.9875' and F(y[24], 4) == '0.0977' and F(abs(vA[1]), 2) == '1.99' and F(abs(vA[24]), 0) == '352')
C = D('cusps'); r = np.abs(C['D']) / np.array([co(vA, n) for n in C['n']])[:, None] / ((1 - 0.5 * 2 ** (beta - 3)) * C['tau'] ** (beta - 3)); c(r'differ from $1$ by at most $10^{-4}$ for $10^{-8}\le\tau\le10^{-5}$ and by at most $0.4$ per cent up to $\tau=10^{-3}$', np.abs(r[:, C['tau'] < 1e-5] - 1).max() < 1.05e-4 and np.abs(r - 1).max() < 4e-3, np.abs(r - 1).max())
from math import comb
L = D('local'); xi = L['xi']; pr = lambda s: sum((-1) ** i * comb(5, i) * np.maximum(s * i - xi, 0.0) ** beta for i in range(6)); dv = {k: np.sqrt(np.mean((L[k] - pr(1 if k[-1] == 'p' else -1)) ** 2) / np.mean(pr(1 if k[-1] == 'p' else -1) ** 2)) for k in L.files if k != 'xi' and not k.startswith('n20')}
c(r'is $0.3$, $0.14$ and $0.4$ per cent for $n=1$, $5$ and $10$, and $0.9$ to $1.2$ per cent for $n=15$', [F(100 * max(dv['n%d_p' % n], dv['n%d_m' % n]), d) for n, d in ((1, 1), (5, 2), (10, 1))] == ['0.3', '0.14', '0.4'] and [F(100 * f(dv['n15_p'], dv['n15_m']), 1) for f in (min, max)] == ['0.9', '1.2'], dv)
Z = D('special'); bs = float(Z['beta']); am = float(Z['amp']); lf = float(Z['left']); c(r'$c_*=1.2954173145$', F(float(Z['cst']), 10) == '1.2954173145'); c(r'=504.6\,(c-c_*)_+^{3.545}', F(am, 1) == '504.6' and F(bs, 3) == '3.545'); c(r'it tends to $-604.41$', F(lf, 2) == '-604.41')
i = int(np.argmin(np.abs(Z['x'] - 1e-6))); c(r'the increase is $3.757$, and the predicted value is $3.756$', F(Z['d3'][i] - lf, 3) == '3.757' and F(am * bs * (bs - 1) * (bs - 2) * 1e-6 ** (bs - 3), 3) == '3.756', (Z['d3'][i] - lf, am * bs * (bs - 1) * (bs - 2) * 1e-6 ** (bs - 3)))
M = J('remainder'); al = ['0.3', '0.4', '0.55', '0.65', '0.8', '0.9']; fp = {a: M['fits'][a + 'p'] for a in al}; fg = {a: M['fits'][a + 'g'] for a in al}; sr = lambda f: f['free'][0] / f['S']
c(r'by factors between $1.7$ and $3.8$ for the periodic maps and between $4.7$ and $6.5$ for the others', [F(f(v['growth'] for v in q.values()), 1) for q in (fp, fg) for f in (min, max)] == ['1.7', '3.8', '4.7', '6.5']); o5 = [a for a in al if a != '0.55']
c(r'is between $0.96$ and $1.02$ of $S_*$, except for $\alpha=0.55$', F(min(sr(fp[a]) for a in o5), 2) == '0.96' and F(max(sr(fp[a]) for a in o5), 2) == '1.02'); c(r'at most $6.5$ per cent for this map, and by at most $3.4$ per cent for the five others', F(100 * fp['0.55']['largest'], 1) == '6.5' and F(100 * max(fp[a]['largest'] for a in o5), 1) == '3.4')
c(r'is between $0.97$ and $1.09$ of the heuristic value $S_{\mathrm{ind}}$ for $\alpha\ge0.4$; for $\alpha=0.3$, where only twelve steps are available, the quotient is $1.5$', F(min(sr(fg[a]) for a in al[1:]), 2) == '0.97' and F(max(sr(fg[a]) for a in al[1:]), 2) == '1.09' and F(sr(fg['0.3']), 1) == '1.5' and fg['0.3']['n'] == 12)
z = [M['runs'][a + 'p']['S'] / fp[a]['S'] for a in al]; c(r'between two and ten times larger than $S_*$', min(z) > 2 and max(z) < 10, z)
# ---- 10.6 and E.4
G = D('steps'); d = G['d']; c(r'There are $71$ parameters in $[-2.5\cdot10^{-3},2.5\cdot10^{-3}]$', len(G['ZA']) == 71 and len(G['ZB']) == 13); c(r'which is $1.8\cdot10^6$ along (A) and $9.9\cdot10^3$ along (B)', F(w[0] / 1e6, 1) == '1.8' and F(w[1] / 1e3, 1) == '9.9'); c(r'$|K_*|=22.43$ along (A) and $6.97$ along (B)', F(K[0], 2) == '22.43' and F(K[1], 2) == '6.97'); c(r'the limit is $1.76\cdot10^6$ and $9.9\cdot10^3$', F(w[0] / 1e6, 2) == '1.76')
A, B = np.abs(G['A']), np.abs(G['B']); c(r'Along (B) the error decreases from $34$ to $1.2\cdot10^{-4}$, almost', F(B[0], 0) == '34' and F(1e4 * B[-1], 1) == '1.2', (B[0], B[-1])); c(r'only from $277$ to $0.039$, irregularly', F(A[0], 0) == '277' and F(A[-1], 3) == '0.039'); r = A / (w[0] * d ** (ia - 3)); c(r'lies between $0.2$ and $2.2$ for all nineteen steps', F(r.min(), 1) == '0.2' and F(r.max(), 1) == '2.2' and len(d) == 19, (r.min(), r.max()))
s = (d < 3.6e-4) & (d > 1.2e-4); c(r'it stays between $3.2$ and $3.9$', F(A[s].min(), 1) == '3.2' and F(A[s].max(), 1) == '3.9'); r = B / (float(G['cB']) * d ** 2); c(r'the errors are up to twice as large as the $\delta^2$ term alone', r[d < 1e-4].max() < 2.1, r[d < 1e-4].max()); c(r'is $8.3\cdot10^6\,\delta^2+\kappa', F(float(G['cB']) / 1e6, 1) == '8.3'); c(r'the larger one for $\delta<7\cdot10^{-6}$', near((w[1] / float(G['cB'])) ** (1 / (5 - ia)), 7e-6, 5e-7), (w[1] / float(G['cB'])) ** (1 / (5 - ia)))
z = sorted(G['ZA'].tolist(), key=lambda v: abs(v[1])); c(r'at $\eps=-3.2\cdot10^{-6}$ ($n=26$), at $\eps=1.1\cdot10^{-4}$ and $-1.3\cdot10^{-4}$ ($n=27$), at $2.5\cdot10^{-4}$ ($n=24$) and at $-3.0\cdot10^{-4}$ ($n=25$)', [(int(n), '%.1e' % v) for n, v in z[:5]] == [(26, '-3.2e-06'), (27, '1.1e-04'), (27, '-1.3e-04'), (24, '2.5e-04'), (25, '-3.0e-04')]); z = sorted(G['ZB'].tolist(), key=lambda v: abs(v[1])); c(r'the nearest at $-1.0\cdot10^{-5}$ ($n=26$) and at $3.6\cdot10^{-4}$ and $-4.1\cdot10^{-4}$ ($n=27$)', [(int(n), '%.1e' % v) for n, v in z[:3]] == [(26, '-1.0e-05'), (27, '3.6e-04'), (27, '-4.1e-04')])
mn = {n: min(v for k, v in G['ZA'] if k == n) for n in (21, 22, 23, 24, 25)}; c(r'$\eps=2.34\cdot10^{-3}$ for $n=21$, $1.55\cdot10^{-3}$ for $n=22$, $8.6\cdot10^{-4}$ for $n=23$, $2.5\cdot10^{-4}$ for $n=24$, $-3.0\cdot10^{-4}$ for $n=25$', ['%.2e' % mn[21], '%.2e' % mn[22], '%.1e' % mn[23], '%.1e' % mn[24], '%.1e' % mn[25]] == ['2.34e-03', '1.55e-03', '8.6e-04', '2.5e-04', '-3.0e-04'], mn)
V = D('lamfour'); c(r'computed from the recursion at $641$ parameters $\eps$ along (A) and at $201$ parameters along (B)', (np.abs(V['epsA'] / 7.8125e-6 - np.round(V['epsA'] / 7.8125e-6)) < 1e-3).sum() == 641 and len(V['epsB']) == 201, len(V['epsA']))
# ---- 10.7
Q = D('corr'); n = np.arange(60); r = float(Q['r']); c(r'$|C_n|\le0.016\,r^n$', np.max(np.abs(Q['C']) / r ** n) < 0.016); c(r'after $n=9$, $18$, $26$, $35$, $44$ and $53$', [int(k) for k in np.nonzero(Q['C'][:-1] * Q['C'][1:] < 0)[0]] == [9, 18, 26, 35, 44, 53]); c(r'are bounded by $0.58(n+1)r^n$ along (A) and $0.26(n+1)r^n$ along (B)', np.max(np.abs(Q['dA']) / ((n + 1) * r ** n)) < 0.58 and np.max(np.abs(Q['dB']) / ((n + 1) * r ** n)) < 0.26); c(r'of modulus $r=0.60958$', F(r, 5) == '0.60958')
if 'eigs' in Q.files: u = np.abs(Q['eigs']); u = np.unique(np.round(u[u < 0.99], 5))[::-1]; c(r'$0.57181\pm0.21123\,i$', F(max(Q['eigs'][1:3].real), 5) == '0.57181' and F(max(Q['eigs'][1:3].imag), 5) == '0.21123'); c(r'The next pairs have the moduli $0.5670$, $0.5414$ and $0.5302$', [F(v, 4) for v in u[1:4]] == ['0.5670', '0.5414', '0.5302'], u); c(r'$-17.02\pm13.22\,i$ along (A) and $-10.00\pm3.01\,i$ along (B)', [F(float(f(Q[k])), 2) for k in ('velA', 'velB') for f in (np.real, np.imag)] == ['-17.02', '13.22', '-10.00', '3.01'], (Q['velA'], Q['velB'])); c(r'$-3.3516934642$ & $-1.4462579536$', near(float(Q['dvarA']), -3.3516934642, 6e-11) and near(float(Q['dvarB']), -1.4462579536, 6e-11)); c(r'$\mu(\phi)=0.097466031$, $\sigma^2(\phi)=0.054012483$', F(float(Q['mean']), 9) == '0.097466031' and F(float(Q['var']), 9) == '0.054012483')
# ---- 10.8
W = J('rho'); q = W['M']; Lm, Nu = np.array(q['Lam']), np.array(q['nu']); c(r"$\Lambda'''(28)=0.000632$ and $\nu'''(28)=-0.00228$", F(q['deriv']['Lam'][3], 6) == '0.000632' and F(q['deriv']['nu'][3], 5) == '-0.00228'); c(r"$\nu'(28)=1.0029$", F(q['deriv']['nu'][1], 4) == '1.0029'); c(r"$\Lambda'(28)=0.0242900$ and $\nu'(28)=1.002861$", F(q['near'][0], 7) == '0.0242900' and F(q['near'][1], 6) == '1.002861'); sm = W['S']; l = np.array([sm[k]['lam'] for k in ('27.5', '27.75', '28.0', '28.25', '28.5')]); zz = np.array([sm[k]['z'] for k in ('27.5', '27.75', '28.0', '28.25', '28.5')])
for i, k in enumerate((27.5, 27.75, 28, 28.25, 28.5)): c('$%g$ & $%.6f$ & $%.6f\\pm%.6f$ & $%.1f$ & $%.5f$ & $%.5f\\pm%.5f$ & $%.1f$' % (k, Lm[i], *l[i], (l[i, 0] - Lm[i]) / l[i, 1], Nu[i], *zz[i], (zz[i, 0] - Nu[i]) / zz[i, 1]), True)
if (HERE/'data/rho_models.json').exists(): X = J('rho_models'); a = np.array([v[0] for v in X['fits'].values()]); c(r'are between $2.9\cdot10^{-7}$ and $7.2\cdot10^{-7}$', F(1e7 * a.min(), 1) == '2.9' and F(1e7 * a.max(), 1) == '7.2', a); nd = X['near_degrees']; c(r'change by at most $3.2\cdot10^{-7}$ and $1.9\cdot10^{-6}$', F(1e7 * max(abs(nd[k][0] - nd['31'][0]) for k in ('27', '35')), 1) in ('3.1', '3.2') and F(1e6 * max(abs(nd[k][1] - nd['31'][1]) for k in ('27', '35')), 1) in ('1.8', '1.9'), nd)
# ---- D, E, F
K = json.load(open(HERE.parent/'splines_results/check_constants.json')); K1 = json.load(open(HERE.parent/'splines_results/constants.json')); th = float(K['Theta'].split()[0].strip('[')); hi = lambda s: float(s.strip('[]').split(',')[1])
def up(text, v): m, _, k = text.partition('e'); u = 10.0 ** (int(k or 0) - len(m.partition('.')[2])); return -1e-12 * v <= float(text) - v < 1.0001 * u          # a bound, rounded up in its last digit
rows = {1: ('23.44 & 0.97509 & 2.332 & 2.332', (K['C_1(delta), u=1/8'], th + K['vartheta, u=1/8'])), 2: ('4.81 & 0.94492 & 2.033e2 & 2.033e2', (K['C2'], th ** 2)), 3: ('64.80 & 0.91852 & 1.003e4 & 1.617e5', (K['C3'], th ** 3)), 4: ('2122.12 & 0.89287 & 7.555e5 & 3.203e9', (K['C4'], th ** 4))}
for k, (s, v) in rows.items(): c(s + ' & ' + F(N['H'][k - 1], 4), all(up(a, b) for a, b in zip(s.split(' & '), (*v, K['sep'][str(k)], K['one'][str(k)]))), (v, K['sep'][str(k)], K['one'][str(k)]))
q = [[K[s][k] / N['H'][int(k) - 1] for k in '234'] for s in ('sep', 'one')]; c(r'by factors of about $23$, $%s$ and $%s$. Those from' % (e(q[0][1]), e(q[0][2])), F(q[0][0], 0) == '23', q); c(r'are larger by $23$, $%s$ and $%s$.' % (e(q[1][1]), e(q[1][2])), F(q[1][0], 0) == '23', q)
c(r'the larger bounds $23.58$, $8.40$, $319.11$ and $21966.00$ for $C_1(\delta)$, $C_2$, $C_3$ and $C_4$', up('8.40', hi(K1['C2'])) and up('319.11', hi(K1['C3'])) and up('21966.00', hi(K1['C4'])), (K1['C2'], K1['C3'], K1['C4'])); c(r'$\|h^{(k)}\|_1\le2.1\cdot10^2$, $1.1\cdot10^4$ and $7.6\cdot10^5$', all(K['sep'][k] <= v for k, v in (('2', 2.1e2), ('3', 1.1e4), ('4', 7.6e5))))
U = D('branches'); c(r'On $t_0<t<t_2=1-f_L^2(1)=0.025434$', F(float(U['t2']), 6) == '0.025434'); c(r'at $1-f_L^3(1)=0.038854$', F(1 - y[3], 6) == '0.038854'); c('without it the difference reaches $8$ per cent', F(100 * np.max((U['pb'] + 1) / (U['pa2'] + 1) - 1), 0) == '8')
X = J('fourthdiff'); c(r'are $0.986$, $0.976$, $0.989$ and $0.996$, and on the left side the differences are $-4.1$, $2.1$, $0.5$ and $0.4$ per cent', [F(v[1] / v[3], 3) for v in X[1:5]] == ['0.986', '0.976', '0.989', '0.996'] and [F(100 * v[2] / v[3], 1) for v in X[1:5]] == ['-4.1', '2.1', '0.5', '0.4'] and abs(X[5][3]) < 5e-12, [(v[1] / v[3], v[2] / v[3]) for v in X])
X = J('quotients'); r = [X['B'][i][3] / X['B'][i + 1][3] for i in range(4)]; c(r'the factor decreases from $4.1$ to $2.5$', F(r[0], 1) == '4.1' and F(r[-1], 1) == '2.5'); X = J('alpha')['rows']; c(r'$\|h^{[1]}\|_1=20.5$ for $\alpha=0.9$', F(X['0.9']['n1'], 1) == '20.5'); ra = {}
for a in ('0.6', '0.75', '0.9'): v = np.array(X[a]['err']); dd = 10.0 ** -np.arange(2, 9); b = 1 / float(a) - 1; u = v / (dd ** b * np.log(1 / dd)); ra[a] = (100 * (u[2:].max() / u[2:].min() - 1), v[2] / v[-1])
c(r'they vary by $18$, $6$ and $20$ per cent for $\alpha=0.6$, $0.75$ and $0.9$, while the errors decrease by the factors $196$, $10$ and $1.7$', [F(ra[a][0], 0) for a in ra] == ['18', '6', '20'] and F(ra['0.6'][1], 0) == '196' and F(ra['0.75'][1], 0) == '10' and F(ra['0.9'][1], 1) == '1.7', ra); c(r'are $4.70$, $9.67$, $19.8$, $29.1$, $38.8$, $49.7$ and $59.5$', all(near(p, q, 0.06) for p, q in zip(X['1']['dq'], (4.70, 9.67, 19.8, 29.1, 38.8, 49.7, 59.5))) and F(X['1']['dq'][0], 2) == '4.70')
f = D('fit'); c(r'are $3.12\cdot10^{-7}$, $5.10\cdot10^{-7}$ and $4.61\cdot10^{-6}$ on the grid', F(1e7 * np.abs(f['df']).max(), 2) == '3.12'); c(r'are largest near $s=0.19$', F(f['s'][np.argmax(np.abs(f['df']))], 2) == '0.19'); c(r'the $1401$ computed values of $r$', len(f['rm']) == 1401)
# ---- sentences on the range of the expansion, on the range of the fits and on the independent methods
rt = {k: R[k][4] / R[k][3] for k in ('Ap', 'Am', 'Bp', 'Bm')}; s = (eps < 5.1e-3) & (eps > 3e-4); u = np.r_[rt['Ap'][s], rt['Am'][s]]
c(r'between $0.7$ and $1.8$, for $3\cdot10^{-4}\le|\eps|\le5\cdot10^{-3}$, and only for smaller $|\eps|$ is $R_4$ smaller for both signs', F(u.min(), 1) == '0.7' and F(u.max(), 1) == '1.8' and max(rt['Ap'][eps < 3e-4].max(), rt['Am'][eps < 3e-4].max()) < 1 and rt['Am'][s][-1] > 1, u)
c(r'Along (B) the quotient is $0.16$ at $|\eps|=5\cdot10^{-3}$ and $0.02$ at the smallest step', F(max(rt['Bp'][2], rt['Bm'][2]), 2) == '0.16' and F(rt['Bp'][-1], 2) == '0.02' and F(rt['Bm'][-1], 2) == '0.02', (rt['Bp'], rt['Bm']))


def slope(key, dmax):
    """the coefficient of the logarithm from the steps delta <= dmax, divided by the predicted one"""
    q = M['runs'][key]; d, v = np.array(q['deltas']), np.array(q['E']); i = d <= dmax * 1.001; d, v = d[i], v[i]; v = v / d ** (1 / q['alpha']); X = np.c_[np.log(1 / d), np.ones(len(d)), d ** (q['k'] + 1 - 1 / q['alpha'])]
    return np.linalg.lstsq(X / v[:, None], np.ones(len(v)), rcond=None)[0][0] / M['fits'][key]['S'], len(d)


c(r'it is $1.43$ for $\delta\le5\cdot10^{-3}$, $1.19$ for $\delta\le10^{-3}$ and $1.04$ for $\delta\le10^{-4}$', [F(slope('0.55p', v)[0], 2) for v in (5e-3, 1e-3, 1e-4)] == ['1.43', '1.19', '1.04'], [slope('0.55p', v) for v in (5e-3, 1e-3, 1e-4)])
u = [slope(a + 'p', 1e-3)[0] for a in o5]; c(r'the quotients are between $1.00$ and $1.04$ if only the steps $\delta\le10^{-3}$ are used', F(min(u), 2) == '1.00' and F(max(u), 2) == '1.04', u)
u = [slope(a + 'g', 1e-3)[0] for a in al[1:]]; v = slope('0.3g', 1e-3); c(r'With the steps $\delta\le10^{-3}$ only, these numbers become $0.98$ to $1.15$ and $2.1$; for $\alpha=0.3$', F(min(u), 2) == '0.98' and F(max(u), 2) == '1.15' and F(v[0], 1) == '2.1' and v[1] == 9, (u, v))
L1, L2 = np.log(G['d']), np.log(np.abs(G['A'])); c(r'gives the prefactor $1.7\cdot10^6$, close to $\kappa|K_*|^{1/\alpha}$. A fit with a free exponent gives $1.19$', F(np.exp(np.mean(L2 - (ia - 3) * L1)) / 1e6, 1) == '1.7' and F(np.polyfit(L1, L2, 1)[0], 2) == '1.19')
v = np.array(J('alpha')['rows']['0.6']['err']); u = np.log10(v[:-1] / v[1:]); m = 10.0 ** -np.arange(2.5, 8); w6 = 1 / 0.6 - 1 - 1 / np.log(1 / m)
c(r'are $0.39$, $0.44$, $0.53$, $0.58$, $0.59$ and $0.60$, and the effective exponent $\beta-1/\log(1/\delta)$ of the predicted rate increases from $0.49$ to $0.61$', [F(x, 2) for x in u] == ['0.39', '0.44', '0.53', '0.58', '0.59', '0.60'] and F(w6[0], 2) == '0.49' and F(w6[-1], 2) == '0.61', (u, w6))
f = HERE.parent/'splines_results/compare_adapted.json'
if f.exists(): u = json.load(open(f)); c(r'is $4.1$ for cubic and $3.8$ for quintic splines, which is $10^{-4}$ of its norm', F(u['order3']['L1'], 1) == '4.1' and F(u['order5']['L1'], 1) == '3.8' and F(1e4 * u['order3']['L1'] / u['norm'], 0) == '1', u)
c(r'agree to relative accuracy $10^{-5}$ along (A) and $5\cdot10^{-7}$ along (B)', '-3.3516612' in T and abs(3.3516612 / 3.3516934642 - 1) < 1.05e-5 and '-1.4462573' in T and abs(1.4462573 / 1.4462579536 - 1) < 5e-7)
print('%d numbers or groups of numbers agree, %d do not' % (good, bad)); sys.exit(1 if bad else 0)
