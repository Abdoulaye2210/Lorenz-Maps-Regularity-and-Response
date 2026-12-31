"""Figures of the paper, drawn from the files in data/ (style and colours: plotstyle.py).
One file for every panel, with its legend above the frame and short notes with arrows inside the frame, written to figs/.
A line joins computed values, and the pale band behind it, in a tint of the same colour, is the prediction.  Blue: the map f_L and family (A);
orange: the Lorenz flow, its simulations and family (B).  Several values of j, n or alpha: colours from cold to warm, all listed in the legend.
There are no symbols on the curves.  Every arrow ends on the curve that it names and has the colour of that curve.
In every panel the curves come first, in a fixed order; check_figures.py relies on it.
usage: python3 make_figures.py [names]          with --test the notes that touch a curve or another text are reported, and all arrows are measured"""
import os, sys, json, pathlib, numpy as np
from math import factorial, comb, log
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); DATA = HERE/'data'
from plotstyle import *
load = lambda n: np.load(DATA/(n + '.npz'))
OB = load('orbit'); beta = float(OB['beta']); ia = beta + 1; kappa = float(OB['kappa']); cn = OB['c']; yn = OB['y']
b3 = beta * (beta - 1) * (beta - 2); b4 = b3 * (beta - 3)
done = []


def out(fig, name):
    if '--test' in sys.argv: inspect(fig, name)
    save(fig, 'figs/%s.pdf' % name); done.append((name, fig))


def fig_model():
    """the map f_L and its invariant density, with a histogram of crossings of the Lorenz flow"""
    D = load('model'); h = load('hist'); s, f = D['s'], D['f']
    fig, ax = panel(); d, = ax.plot([-1, 1], [-1, 1], **refer()); r, = ax.plot(s, f, **main()); l, = ax.plot(-s, -f, **main())
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ticks(ax.xaxis, [-1, -0.5, 0, 0.5, 1], '%.1f', 0.1); ticks(ax.yaxis, [-1, -0.5, 0, 0.5, 1], '%.1f', 0.1)
    ax.set_xlabel('$s$'); ax.set_ylabel('$f_L(s)$'); MAP(ax, l, r, d)
    legend(ax, [line('map $f_L$'), dash('diagonal')]); out(fig, 'model_a')
    fig, ax = panel(); c, = ax.plot(np.r_[-1, D['x'], 1], np.r_[0, D['h'], 0], **main()); histogram(ax, h['H'], np.r_[h['c'] - 0.02, h['c'][-1] + 0.02])
    ax.set_xlim(-1.04, 1.04); ax.set_ylim(-0.045, 1.3); ticks(ax.xaxis, [-1, -0.5, 0, 0.5, 1], '%.1f', 0.1); ticks(ax.yaxis, [0, 0.4, 0.8, 1.2], '%.1f', 0.1)
    ax.set_xlabel('$s$'); ax.set_ylabel('$h(s)$'); note(ax, 'density $h$\nof the map', 0.32, (0.825, 0.86), c); text(ax, '$4\\cdot10^6$ crossings\nof the flow', (0.5, 0.21), c=ORANGE)
    note(ax, 'zero of\norder $\\beta$', -0.955, (0.135, 0.46), c); note(ax, 'zero of\norder $\\beta$', 0.955, (0.865, 0.46), c)
    legend(ax, [line('density $h$'), area('histogram of the flow')]); out(fig, 'model_b')


def fig_endpoint():
    """the endpoint law for h and its first four derivatives"""
    D = load('endpoint'); t, d, kj, gj = D['t'], D['d'], D['kj'], D['gj']; tt = np.array([3e-9, 0.04])
    H = scale(5); fig, ax = panel(rows=2); C = []
    for j in range(5): ax.loglog(tt, kj[j] * tt ** (beta - j), **back(H[j])); C += ax.loglog(t, np.abs(d[j]), **main(H[j]))
    ax.set_xlim(3e-10, 4e-2); ax.set_ylim(1e-31, 1e14); logticks(ax.xaxis, [-8, -6, -4, -2]); logticks(ax.yaxis, [-30, -20, -10, 0, 10], minor=False); ax.yaxis.set_minor_locator(FixedLocator([10.0 ** e for e in range(-30, 14, 2)]))
    ax.set_xlabel('$t$'); ax.set_ylabel(r'$|h^{(j)}(-1+t)|$')
    for j in range(5): tag(ax, '$%d$' % j, (tt[0], kj[j] * tt[0] ** (beta - j)), (-3.6, 0), 'right', c=H[j])
    x = 5e-6; triangle(ax, (x, kj[0] * x ** beta * 2e-3), 2.2e-4, beta, '$1$', r'$\beta=3.44$', c=H[0]); note(ax, r'slope $\beta-4=-0.56$', 3e-5, (0.58, 0.925), C[4])
    legend(ax, values('$j=$', range(5), H), cp(H)); out(fig, 'endpoint_a')
    fig, ax = panel(rows=2)
    for j in range(5): ax.semilogx(tt, [gj[j]] * 2, **back(H[j])); c, = ax.semilogx(t, (d[j] / (kj[j] * t ** (beta - j)) - 1) / t, **main(H[j]))
    ax.set_yscale('log'); ax.set_xlim(3e-9, 4e-2); ax.set_ylim(5.2, 108); logticks(ax.xaxis, [-8, -6, -4, -2])
    ax.yaxis.set_major_locator(FixedLocator([10, 20, 50, 100])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: '$%g$' % v)); ax.yaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_locator(FixedLocator([6, 7, 8, 9, 30, 40, 60, 70, 80, 90]))
    ax.set_xlabel('$t$'); ax.set_ylabel(r'$[\,h^{(j)}(-1+t)/(\kappa_jt^{\beta-j})-1\,]/t$')
    for j in range(5): tag(ax, r'$\gamma_{%d}=%.2f$' % (j, gj[j]), (1e-6, gj[j]), (0, 3.4 if j else -3.4), 'center', 'bottom' if j else 'top', c=H[j])
    legend(ax, values('$j=$', range(5), H), cp(H)); out(fig, 'endpoint_b')


def fig_orbitsing():
    """the third derivative of h near 1 and the jumps of the fourth at points of the orbit of 1"""
    D = load('orbitsing'); x, h3 = D['x'], D['h3']; m = yn[1:10] > 0.875
    fig, ax = panel(right=0.145); c, = ax.plot(x, h3, **main()); ax.plot(yn[1:10][m], D['y3'][m], ls='', marker='|', ms=14, mew=1.3, color=RED, zorder=4)
    ax.set_xlim(0.875, 1); ax.set_ylim(-43, 0); ticks(ax.xaxis, [0.88, 0.92, 0.96, 1.0], '%.2f', 0.01); ticks(ax.yaxis, [-40, -30, -20, -10, 0], '%d', 2)
    ax.set_xlabel('$s$'); ax.set_ylabel("$h'''(s)$")
    for i in range(8): tag(ax, '$y_{%d}$' % (i + 1), (yn[1 + i], D['y3'][i]), ((-3.4, 1.6) if i == 0 else (3.6, -5.0) if i < 6 else (1.8, -9.0)), 'right' if i == 0 else 'left' if i < 6 else 'center', 'bottom' if i == 0 else 'top', c=RED)
    text(ax, 'cusp of exponent\n$\\beta-3=0.44$\nat every $y_n$', (0.300, 0.845), c=BLUE); q = 0.0011; more(ax, float(yn[2]) - q, (0.480, 0.835), c); more(ax, float(yn[3]) - q, (0.430, 0.755), c)
    legend(ax, [line("third derivative $h'''$"), tick(r'points $y_1,\dots,y_8$', RED)]); out(fig, 'orbitsing_a')
    fig, ax = panel(rows=2); tau = D['tau']; tt = np.array([3e-9, 3e-3]); H = scale(5)
    for i, (n, q) in enumerate(zip(D['n'], H)): ax.loglog(tt, cn[n] * b4 * tt ** (beta - 4), **back(q)); c, = ax.loglog(tau, D['J'][i], **main(q)); tag(ax, '$%d$' % n, (tt[1], cn[n] * b4 * tt[1] ** (beta - 4)), (3.6, {1: 2.4, 5: -1.8, 10: -0.8}.get(int(n), 0)), c=q)
    ax.set_xlim(3e-9, 3e-2); ax.set_ylim(2e-3, 3e6); logticks(ax.xaxis, [-8, -6, -4, -2]); logticks(ax.yaxis, [-2, 0, 2, 4, 6])
    ax.set_xlabel(r'$\tau$'); ax.set_ylabel(r'$h^{(4)}(y_n-\tau)-h^{(4)}(y_n+\tau)$')
    triangle(ax, (1.0e-8, 0.45), 6e-7, beta - 4, '$1$', r'$4-\beta=0.56$', below=False); note(ax, 'the smooth part\nof $h^{(4)}$ takes over', float(tau[-5]), (0.685, 0.095), c)
    legend(ax, values('$n=$', D['n'], H), cp(H)); out(fig, 'orbitsing_b')


def fig_derivs():
    """the first three derivatives of the density in the parameter, families (A) and (B)"""
    D = load('derivs'); x = D['x']; sc = {1: (1, ''), 2: (1, ''), 3: (1e4, r'$10^{-4}\,$')}; ORD = {1: 'first', 2: 'second', 3: 'third'}
    lim = {'A1': (-5.6, 7.8, [-4, 0, 4], 1), 'B1': (-2.4, 2.35, [-2, -1, 0, 1, 2], 0.25), 'A2': (-330, 360, [-300, 0, 300], 100), 'B2': (-300, 220, [-300, -150, 0, 150], 50),
           'A3': (-5.2, 3.5, [-4, -2, 0, 2], 0.5), 'B3': (-1.8, 2.3, [-1, 0, 1, 2], 0.25)}
    for f, c in (('A', BLUE), ('B', ORANGE)):
        for n in (1, 2, 3):
            fig, ax = panel(h=2.02, bottom=0.43); s, lab = sc[n]; v = D['%s%d' % (f, n)] / s; ax.plot([-1, 1], [0, 0], **refer('-', 0.8)); l, = ax.plot(x, v, **main(c, 1.4 if f + str(n) == 'A3' else MAIN))
            lo, hi, tk, mi = lim['%s%d' % (f, n)]; ax.set_xlim(-1, 1); ax.set_ylim(lo, hi); ticks(ax.xaxis, [-1, -0.5, 0, 0.5, 1], '%.1f', 0.1); ticks(ax.yaxis, tk, '%g', mi)
            ax.set_xlabel('$s$'); ax.set_ylabel(lab + '$h^{[%d]}(s)$' % n)
            if n == 1:
                note(ax, 'density\nincreases', 0.17 if f == 'A' else 0.13, (0.835, 0.83), l)
                text(ax, 'density decreases', (0.5, 0.075), c=c); q = 0.47 if f == 'A' else 0.40; more(ax, -q, (0.40, 0.150), l); more(ax, q, (0.60, 0.150), l)
            if n == 2:
                q = 0.55 if f == 'A' else 0.40; text(ax, '$h^{[2]}>0$', (0.5, 0.86), c=c); more(ax, -q, (0.355, 0.85), l); more(ax, q, (0.645, 0.85), l); note(ax, '$h^{[2]}<0$', 0.0, (0.5, 0.40 if f == 'A' else 0.43), l)
            if n == 3 and f == 'A':
                y10, y18 = float(yn[10]), float(yn[18]); text(ax, 'cusps at the\npoints of the\norbits of $\\pm1$', (0.5, 0.30), c=c); more(ax, -y18, (0.315, 0.355), l); more(ax, y18, (0.685, 0.355), l); note(ax, '$y_{10}$', y10, (0.940, 0.080), l)
            if n == 3 and f == 'B': note(ax, 'cusps about\n$100$ times\nsmaller', 0.295, (0.785, 0.80), l)
            legend(ax, [line('%s derivative $h^{[%d]}$, family (%s)' % (ORD[n], n, f), c)]); out(fig, 'derivs_%s%d' % (f, n))


def fig_taylor():
    """the Taylor remainders of the density in L^1"""
    D = load('taylor'); N = load('norms'); e = D['eps']; ee = np.geomspace(2e-5, 1e-2, 60); dots = (0, (3.2, 2.2)); H = scale(5); LT = [mix(h, '#FFFFFF', 0.62) for h in H]
    for f in 'AB':
        fig, ax = panel(right=0.15, rows=2); P, Q = D[f + 'p'], D[f + 'm']; K = []
        for n, h in enumerate(H):
            if n < 4: law = N[f][n] * ee ** (n + 1) / factorial(n + 1)
            m = (e < 6e-3) & ((n < 4) | (f == 'A') | (e > 5e-5))
            if n == 4: C4 = np.exp(np.mean(np.log(np.r_[P[n][m], Q[n][m]] / np.r_[e[m], e[m]] ** ia))); law = C4 * ee ** ia
            b, = ax.loglog(ee, law, **back(h)); ax.loglog(e[m], P[n][m], **main(LT[n], 2.4)); ax.loglog(e[m], Q[n][m], **main(h, 1.3, 3.5, dots)); tag(ax, '$%d$' % n, (ee[0], law[0]), (-3.6, {'A3': 2.4, 'A4': -2.6}.get(f + str(n), 0)), 'right', c=h); K.append(law)
        ax.set_xlim(7e-6, 1e-2); ax.set_ylim(1e-17, 3); logticks(ax.xaxis, [-5, -4, -3, -2]); logticks(ax.yaxis, [-15, -10, -5, 0], minor=False)
        ax.set_xlabel(r'$|\varepsilon|$'); ax.set_ylabel(r'$\|R_n(\varepsilon)\|_{L^1}$')
        text(ax, 'slope $n+1$ for $n\\le3$', (0.40, 0.915)); x = 1.5e-4; triangle(ax, (x, C4 * x ** ia * 10 ** (-1.9 if f == 'A' else -1.6)), 6.0e-4, ia, '$1$', r'$1/\alpha=4.44$', c=H[4])
        legend(ax, values('$n=$', range(5), H), [line(r'$\varepsilon>0$', LT, lw=2.4), line(r'$\varepsilon<0$', H, ls=dots, lw=1.3), wide('predicted', H)]); out(fig, 'taylor_' + f)


def fig_cusps():
    """a cusp of h^[3] along family (A) and the increments at five points of the orbit of 1"""
    D = load('cusps'); n0 = int(D['n0']); w, v = D['w'], D['v']; c = b3 * cn[n0] * OB['ydotA'][n0] ** 3
    r = (w > 0) & (w < 2e-3); p1 = np.polyfit(w[r], v[r], 1); ww = np.unique(np.r_[np.linspace(-6e-3, 6e-3, 200), -np.geomspace(1e-7, 6e-3, 80)]); pre = 1e-4 * (np.polyval(p1, ww) + c * np.maximum(-ww, 0) ** (beta - 3))
    fig, ax = panel(); l, = ax.plot(1e3 * w, 1e-4 * v, **main()); b, = ax.plot(1e3 * ww, pre, **back(GREEN))
    lo, hi = 1e-4 * v.min(), 1e-4 * v.max(); ax.set_xlim(-6, 6); ax.set_ylim(lo - 0.10 * (hi - lo), hi + 0.10 * (hi - lo)); ticks(ax.xaxis, [-6, -3, 0, 3, 6], '%d', 1)
    ax.yaxis.set_major_locator(MultipleLocator(0.2)); ax.yaxis.set_major_formatter(FuncFormatter(lambda q, p: '$%.1f$' % q)); ax.yaxis.set_minor_locator(MultipleLocator(0.05))
    ax.set_xlabel(r'$10^{3}(s-y_{%d})$' % n0); ax.set_ylabel(r'$10^{-4}\,h^{[3]}(s)$')
    k = int(np.argmin(np.abs(w))); note(ax, 'cusp at $y_{10}$,\nexponent\n$\\beta-3=0.44$', (0, 1e-4 * v[k]), (0.745, 0.54), l); note(ax, 'computed', -4.2, (0.20, 0.52), l); note(ax, 'predicted', -4.4, (0.62, 0.075), b)
    legend(ax, [line('$h^{[3]}$, family (A)'), wide('predicted cusp', GREEN)]); out(fig, 'cusps_a')
    fig, ax = panel(rows=2); tau = D['tau']; tt = np.array([3e-9, 3e-3]); a = [abs(b3 * cn[n] * OB['ydotA'][n] ** 3) * (1 - 0.5 * 2 ** (beta - 3)) for n in D['n']]; H = scale(5)
    for i, (n, q) in enumerate(zip(D['n'], H)): ax.loglog(tt, a[i] * tt ** (beta - 3), **back(q)); ax.loglog(tau, np.abs(D['D'][i]), **main(q)); tag(ax, '$%d$' % n, (tt[1], a[i] * tt[1] ** (beta - 3)), (3.6, 0), c=q)
    ax.set_xlim(3e-9, 3e-2); ax.set_ylim(3e-3, 1e4); logticks(ax.xaxis, [-8, -6, -4, -2]); logticks(ax.yaxis, [-2, 0, 2, 4])
    ax.set_xlabel(r'$\tau$'); ax.set_ylabel(r'$|\Delta_n(\tau)|$'); x = 3e-7; triangle(ax, (x, a[0] * x ** (beta - 3) * 0.24), 3e-5, beta - 3, '$1$', r'$\beta-3=0.44$'); legend(ax, values('$n=$', D['n'], H), cp(H)); out(fig, 'cusps_b')


def fig_local():
    """the local formula in the parameter and the point; the third derivative at a special parameter"""
    D = load('local'); xi = D['xi']; z = np.linspace(-6, 6, 1201); prof = lambda s, q: sum((-1) ** i * comb(5, i) * np.maximum(s * i - q, 0.0) ** beta for i in range(6))
    fig, ax = panel(rows=2); P, = ax.plot(z, prof(1, z), **back(BLUE, 5.6)); M, = ax.plot(z, prof(-1, z), **back(ORANGE, 5.6))
    for n in (1, 5, 10, 15):                                                  # the curves for the four n coincide in the figure
        for sg, c in (('p', BLUE), ('m', ORANGE)): ax.plot(xi, D['n%d_%s' % (n, sg)], **main(c, 1.5))
    ax.set_xlim(-6, 6); ax.set_ylim(-7.4, 7.8); ticks(ax.xaxis, [-6, -4, -2, 0, 2, 4, 6], '%d', 1); ticks(ax.yaxis, [-6, -3, 0, 3, 6], '%d', 1)
    ax.set_xlabel(r'$\xi$'); ax.set_ylabel(r'$\Delta_\varepsilon(y_n+|\dot y_n\varepsilon|\xi)/(c_n|\dot y_n\varepsilon|^\beta)$')
    note(ax, '$e_-$', -1.50, (0.56, 0.92), M); note(ax, '$e_+$', 1.95, (0.80, 0.78), P); text(ax, 'the curves for\n$n=1,5,10,15$\ncoincide', (0.275, 0.145))
    legend(ax, [line(r'computed, $\dot y_n\varepsilon>0$'), wide('function $e_+$')], [line(r'computed, $\dot y_n\varepsilon<0$', ORANGE), wide('function $e_-$', ORANGE)], columns=True); out(fig, 'local_a')
    D = load('special'); b = float(D['beta']); amp = float(D['amp']) * b * (b - 1) * (b - 2); L = float(D['left']); x = np.r_[0, np.geomspace(1e-9, 3.2e-3, 300)]
    fig, ax = panel(); p, = ax.plot([-3.2, 0], [L, L], **back(GREEN)); q, = ax.plot(1e3 * x, L + amp * x ** (b - 3), **back(GREEN)); l, = ax.plot(1e3 * D['x'], D['d3'], **main())
    ax.set_xlim(-3, 3); ax.set_ylim(-650, -300); ticks(ax.xaxis, [-3, -2, -1, 0, 1, 2, 3], '%d', 0.5); ticks(ax.yaxis, [-600, -500, -400, -300], '%d', 20)
    ax.set_xlabel(r'$10^{3}(c-c_*)$'); ax.set_ylabel(r'$\mathrm{d}^3h_c(0)/\mathrm{d}c^3$')
    note(ax, 'one-sided cusp\nat $c_*$: vertical\ntangent', (0.0, L), (0.235, 0.66), l); note(ax, 'constant\n$-604.41$', -1.7, (0.16, 0.355), p); note(ax, 'exponent\n' + r'$\beta-3=0.545$', 1.35, (0.765, 0.30), q)
    legend(ax, [line('computed'), wide('predicted', GREEN)]); out(fig, 'local_b')


def fig_orders():
    """size of the differences of order k+1 for six exponents: periodic orbit of 1 (a, b), generic maps (c, d)"""
    J = json.load(open(DATA/'remainder.json')); AL = ('0.3', '0.4', '0.55', '0.65', '0.8', '0.9'); H = scale(6); row = values(r'$\alpha=$', AL, H, long=7.0)
    for kd, pa, pb in (('p', 'orders_a', 'orders_b'), ('g', 'orders_c', 'orders_d')):
        fa, ax = panel(h=2.52, right=0.15, rows=2); fb, bx = panel(h=2.52, right=0.15, rows=2)
        for i, (al, h) in enumerate(zip(AL, H)):
            r = J['runs'][al + kd]; d = np.array(r['deltas']); E = np.array(r['E']); ft = J['fits'][al + kd]; a = 1 / r['alpha']; g = r['k'] + 1 - a; S = ft['S']; C1, C2 = ft['fixed']; m = (d < 5e-3) & (d > ft['dmin'] * 0.99)
            dd = np.geomspace(d[m].min() * 0.6, 8e-3, 100); j = np.nonzero(m)[0]; F = dd ** a * (S * np.log(1 / dd) + C1 + C2 * dd ** g)
            ax.loglog(dd, F, **back(h)); ax.loglog(d[j], E[j], **main(h))
            x = np.log(1 / d); bx.plot([4, 22], [4 + 3 * i, 22 + 3 * i], **back(h)); bx.plot(x[j], (E[j] / d[j] ** a - C1 - C2 * d[j] ** g) / S + 3 * i, **main(h))
            tag(bx, '$%s$' % al, (22, 22 + 3 * i), (3.6, 0), c=h); up = i > 2; tag(ax, '$%s$' % al, (dd[0], F[0]), (-3.6, 0) if up else (-2.4, -3.2), 'right' if up else 'center', 'center' if up else 'top', c=h)
            if i == 5: triangle(ax, (6e-9, np.interp(6e-9, dd, F) * 10 ** 1.5), 3e-7, a, '$1$', r'$1/\alpha$', below=False, c=h)
            if i == 0: triangle(ax, (5e-5, np.exp(np.interp(log(5e-5), np.log(dd), np.log(F))) * 10 ** -2.2), 3.2e-4, a, '$1$', r'$1/\alpha$', c=h)
        ax.set_xlim(6e-12, 1e-2); ax.set_ylim(3e-16, 1e-1); logticks(ax.xaxis, [-10, -8, -6, -4, -2]); logticks(ax.yaxis, [-15, -12, -9, -6, -3], minor=False); ax.set_xlabel(r'$\delta$'); ax.set_ylabel(r'$E(\delta)$'); legend(ax, row, cp(H)); out(fa, pa)
        bx.set_xlim(4, 26.4); bx.set_ylim(2, 40.0); ticks(bx.xaxis, [5, 10, 15, 20, 25], '%d', 1); ticks(bx.yaxis, [10, 20, 30, 40], '%d', 2)
        triangle(bx, (15.0, 5.5), 19.0, 1.0, '$1$', '$1$', log=False); bx.set_xlabel(r'$\log(1/\delta)$'); bx.set_ylabel(r'$q(\delta)$'); legend(bx, row, cp(H)); out(fb, pb)


def first_zero(n):
    """the parameter of family (A) at which the orbit of 1 stays positive for n - 1 steps and reaches 0 at step n"""
    from scipy.optimize import brentq
    M = json.load(open(HERE.parent/'model/model.json')); C = np.array([float(v) for v in M['f_cheb']]); al = 1 / ia; cheb = np.polynomial.chebyshev.chebval
    def y(e):
        z = 1.0
        for _ in range(n): z = np.sign(z) * (-1 + (1 - e) * abs(z) ** al * cheb(2 * abs(z) ** al - 1, C))
        return z
    guess = {21: 2.34e-3, 22: 1.55e-3, 23: 8.6e-4, 24: 2.5e-4, 25: -3.0e-4, 26: -7.9e-4, 27: -1.23e-3, 28: -1.62e-3, 29: -1.98e-3, 30: -2.30e-3}[n]; return brentq(y, guess - 2e-5, guess + 2e-5, xtol=1e-15)


def fig_lamfour():
    """the fourth derivative of the Lyapunov exponent as a function of the parameter, families (A) and (B), and an enlargement"""
    D = load('lamfour'); e, v = D['epsA'], D['lamA']; v0 = float(np.interp(0, e, v)); w0 = float(np.interp(0, D['epsB'], D['lamB'])); lab = r"$10^{-6}\,\lambda''''(\varepsilon)$"; fig, ax = panel(h=2.85, rows=2)
    A, = ax.plot(1e3 * e, 1e-6 * v, **main(BLUE, 1.25)); B, = ax.plot(1e3 * D['epsB'], 1e-6 * D['lamB'], **main(ORANGE)); ax.plot([0, 0, 0, 0], [-8.7, 1e-6 * v0, 1e-6 * w0, 1.0], **refer(DOT))
    ax.axvspan(-0.2, 0.2, facecolor=tint(GOLD, 0.26), edgecolor='none', gid=GOLD, zorder=0)
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(-8.7, 1.0); ticks(ax.xaxis, [-2, -1, 0, 1, 2], '%d', 0.2); ticks(ax.yaxis, [-8, -6, -4, -2, 0], '%d', 0.5); ax.set_xlabel(r'$10^3\varepsilon$'); ax.set_ylabel(lab)
    note(ax, 'family (B)', -1.35, (0.20, 0.945), B); note(ax, 'family (A)', -1.02, (0.20, 0.705), A)
    for n in range(21, 31):
        q = first_zero(n); r = np.abs(e - q) < 1.2e-5; i = np.nonzero(r)[0][np.argmin(v[r])]; note(ax, '$%d$' % n, (1e3 * e[i], 1e-6 * v[i]), (0 if n < 30 else 4.0, -13.5 if n > 21 else -17.5), A, tc='offset points', va='top', start=0.4, lw=0.9)
    text(ax, 'cusps where\n$f_\\varepsilon^n(1)=0$, with\nthe value of $n$', (0.755, 0.225), c=BLUE)
    legend(ax, [line('family (A)'), line('family (B)', ORANGE)], [area('enlarged in (b)', GOLD, edge=False), dash(r'$\varepsilon=0$', GRAY, DOT)]); out(fig, 'lamfour_a')
    m = np.abs(e) <= 2.0001e-4; fig, ax = panel(h=2.85); A, = ax.plot(1e4 * e[m], 1e-6 * v[m], **main(BLUE, 1.3)); ax.plot([0, 0], [-3.1, -2.4], **refer(DOT)); ax.set_xlim(-2, 2); ax.set_ylim(-3.1, -2.4)
    ticks(ax.xaxis, [-2, -1, 0, 1, 2], '%d', 0.2); ticks(ax.yaxis, [-3.0, -2.8, -2.6, -2.4], '%.1f', 0.05); ax.set_xlabel(r'$10^4\varepsilon$'); ax.set_ylabel(lab)
    ZA = load('steps')['ZA']
    for n, q, dx in ((26, -3.208e-6, -0.135), (27, -1.273e-4, 0.0), (27, 1.116e-4, 0.0)):
        q = float(ZA[np.argmin(np.abs(ZA[:, 1] - q) + 10 * (ZA[:, 0] != n)), 1]); r = np.abs(e - q) < 2.6e-6; i = np.nonzero(r)[0][np.argmin(v[r])]; u = 1e-6 * v[i]; note(ax, '$n=%d$' % n, (1e4 * e[i], u), (0.5 + 1e4 * e[i] / 4 + dx, (u + 3.1) / 0.7 - 0.135), A)
    text(ax, 'cusps where\n' + r'$f_\varepsilon^n(1)=0$', (0.785, 0.120), c=BLUE)
    legend(ax, [line('family (A)'), dash(r'$\varepsilon=0$', GRAY, DOT)]); out(fig, 'lamfour_b')


def fig_corr():
    """the correlation function of s^2 and its derivatives in the parameter"""
    D = load('corr'); n = np.arange(60); r = float(D['r']); x = np.linspace(0, 60, 200); C = np.abs(D['C'])
    fig, ax = panel(); b, = ax.semilogy(x, D['envC'] * r ** x, **refer()); l, = ax.semilogy(n, C, **main()); ax.set_xlim(-1, 60); ax.set_ylim(1e-16, 1); ticks(ax.xaxis, [0, 20, 40, 60], '%d', 5); logticks(ax.yaxis, [-15, -10, -5, 0], minor=False)
    ax.set_xlabel('$n$'); ax.set_ylabel(r'$|C_n(\phi,\phi)|$'); note(ax, 'bound with the\nrate $r=0.60958$', 27, (0.70, 0.86), b); text(ax, '$C_n$ changes sign', (0.285, 0.27), c=BLUE)
    for k, a in ((9, (0.165, 0.330)), (18, (0.300, 0.330)), (27, (0.420, 0.330))): more(ax, (k, C[k]), a, l)
    legend(ax, [line(r'$|C_n(\phi,\phi)|$'), dash('bound $%g\\,r^n$' % float(D['envC']))]); out(fig, 'corr_a')
    fig, ax = panel(rows=2); L = {}
    for f, c in (('A', BLUE), ('B', ORANGE)): b, = ax.semilogy(x, D['env' + f] * (x + 1) * r ** x, **refer(c=c, lw=1.1)); l, = ax.semilogy(n, np.abs(D['d' + f]), **main(c)); L[f] = b, l
    ax.set_xlim(-1, 60); ax.set_ylim(1e-15, 30); ticks(ax.xaxis, [0, 20, 40, 60], '%d', 5); logticks(ax.yaxis, [-14, -10, -6, -2], minor=False)
    ax.set_xlabel('$n$'); ax.set_ylabel(r'$|\partial_\varepsilon C_{\varepsilon,n}(\phi,\phi)|$'); dB = np.abs(D['dB']); note(ax, 'bound for (A)', 27, (0.72, 0.86), L['A'][0])
    text(ax, 'the derivative along\n(B) changes sign', (0.345, 0.155), c=ORANGE)
    for k, a in ((20, (0.300, 0.245)), (38, (0.500, 0.245)), (55, (0.680, 0.150))): more(ax, (k, dB[k]), a, L['B'][1])
    legend(ax, [line('family (A)'), dash('bound for (A)', BLUE, lw=1.1)], [line('family (B)', ORANGE), dash('bound for (B)', ORANGE, lw=1.1)], columns=True); out(fig, 'corr_b')


def fig_rho():
    """deviation of the models and of the simulations from the tangent line at rho = 28 (a, b); simulations minus models (c, d)"""
    D = load('rho'); x = np.linspace(-0.62, 0.62, 249); y = D['rho'] - 28
    def xaxis(ax):
        ax.set_xlim(-0.62, 0.62); ax.xaxis.set_major_locator(FixedLocator([-0.5, 0, 0.5])); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: '$%.1f$' % (28 + v))); ax.xaxis.set_minor_locator(MultipleLocator(0.05)); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel(r'$\rho$')
    for q, sc, name, lab, lim, tk, mi in (('Lam', 1e4, 'rho_a', r'$10^{4}\,(\Lambda-\Lambda^{\mathrm{lin}})$', (-4, 1.4), [-4, -3, -2, -1, 0, 1], 0.2), ('nu', 1e3, 'rho_b', r'$10^{3}\,(\nu-\nu^{\mathrm{lin}})$', (-0.4, 1.2), [-0.4, 0, 0.4, 0.8, 1.2], 0.1)):
        t = D[q + 'T']; lin = lambda z: t[0] + t[1] * z; S = D['s' + q]; fig, ax = panel(h=2.36, bottom=0.44, rows=2); c4 = lambda z: sc * (np.polyval(D[q + 'P'], z) - lin(z)); c2 = lambda z: sc * 0.5 * t[2] * z ** 2; v = sc * (S[:, 0] - lin(y))
        l, = ax.plot(x, c4(x), **main()); b, = ax.plot(x, c2(x), **back(GREEN)); E = errors(ax, y, v, sc * S[:, 1], lw=1.0, cap=3.0)          # models: polynomial of degree four through the five values
        o, = ax.plot([-1, 1], [0, 0], **refer('-', 0.9)); xaxis(ax); ax.set_ylim(*lim); ticks(ax.yaxis, tk, '%g', mi); ax.set_ylabel(lab)
        if name == 'rho_a': note(ax, 'tangent line', -0.44, (0.21, 0.925), o); note(ax, 'models', -0.42, (0.41, 0.330), l); note(ax, 'second-order\nterm', 0.55, (0.585, 0.150), b)
        else: note(ax, 'tangent line', -0.44, (0.23, 0.095), o); note(ax, 'models', -0.44, (0.37, 0.82), l); note(ax, 'second-order\nterm', 0.55, (0.625, 0.875), b)
        legend(ax, [line('models'), bar('simulations')], [wide('second-order term', GREEN), dash('tangent line', GRAY, '-', 0.9)]); out(fig, name)
    for q, name, lab, lim, tk, mi in (('Lam', 'rho_c', r'$10^{5}\,(\lambda_1-\Lambda)$', (-2, 2), [-2, -1, 0, 1, 2], 0.2), ('nu', 'rho_d', r'$10^{5}\,(\bar z-\nu)$', (-12, 12), [-10, -5, 0, 5, 10], 1)):
        S = D['s' + q]; fig, ax = panel(h=2.26, bottom=0.44); l, = ax.plot([-1, 1], [0, 0], **main(BLUE, 1.4, 1.5)); v, w = 1e5 * (S[:, 0] - D[q]), 1e5 * S[:, 1]; E = errors(ax, y, v, w)
        xaxis(ax); ax.set_ylim(*lim); ticks(ax.yaxis, tk, '%d', mi); ax.set_ylabel(lab); i = 4; up = name == 'rho_c'; note(ax, 'value of the model', -0.375, (0.30, 0.10 if up else 0.91), l)
        note(ax, 'one standard\nerror', (0.5, v[i] + (0.6 if up else -0.6) * w[i]), (0.57, 0.88) if up else (0.62, 0.12), E); legend(ax, [bar('simulation minus model')]); out(fig, name)


def fig_steps():
    """errors of third-order differences of the Lyapunov exponent, and the special parameters"""
    D = load('steps'); d = D['d']; x = np.geomspace(3e-6, 3e-3, 50); fig, ax = panel(rows=2); wA, wB, cB = (float(D[k]) for k in ('wA', 'wB', 'cB'))
    P, = ax.loglog(x, wA * x ** (ia - 3), **back()); ax.loglog(x, cB * x ** 2 + wB * x ** (ia - 3), **back(ORANGE))
    A, = ax.loglog(d, np.abs(D['A']), **main()); B, = ax.loglog(d, np.abs(D['B']), **main(ORANGE))
    ax.set_xlim(3e-6, 3e-3); ax.set_ylim(1e-5, 6e3); logticks(ax.xaxis, [-5, -4, -3]); logticks(ax.yaxis, [-4, -2, 0, 2], minor=False)
    ax.set_xlabel(r'$\delta$'); ax.set_ylabel(r"$|\lambda'''_\delta-\lambda'''|$"); q = 1.8e-4; triangle(ax, (q, (cB * q ** 2 + wB * q ** (ia - 3)) * 10 ** -1.3), 9e-4, 2.0, '$1$', '$2$', c=ORANGE)
    note(ax, 'slope\n$1/\\alpha-3=1.435$', 3.4e-4, (0.33, 0.88), P)
    legend(ax, [line('family (A)'), wide('predicted for (A)')], [line('family (B)', ORANGE), wide('predicted for (B)', ORANGE)], columns=True); out(fig, 'steps_a')
    fig, ax = panel(); a, b = D['ZA'], D['ZB']; A, = ax.plot(1e3 * a[:, 1], a[:, 0], ls='', marker=2, ms=7.6, mew=1.2, color=BLUE); B, = ax.plot(1e3 * b[:, 1], b[:, 0], ls='', marker=3, ms=7.6, mew=1.6, color=ORANGE)      # ticks above and below the level n
    for n in range(20, 29): ax.plot([-3, 3], [n, n], **refer('-', 0.6, SOFT, 1.0))
    ax.set_xlim(-2.6, 2.6); ax.set_ylim(19.4, 28.4); ticks(ax.xaxis, [-2, -1, 0, 1, 2], '%d', 0.2); ticks(ax.yaxis, [20, 22, 24, 26, 28], '%d', 1)
    ax.set_xlabel(r'$10^3\varepsilon$'); ax.set_ylabel('$n$'); k = int(np.argmin(np.abs(a[:, 1]))); box = dict(boxstyle='square,pad=0.08', facecolor='white', edgecolor='none')
    note(ax, 'smallest $n$: $n=21$', (1e3 * a[0, 1], a[0, 0] + 0.2), (0.52, 0.122), A, ground=True); text(ax, 'nearest to\n$\\varepsilon=0$: $n=26$', (0.215, 0.435), c=BLUE, bbox=box); more(ax, (1e3 * a[k, 1], a[k, 0] + 0.28), (0.295, 0.520), A)
    legend(ax, [tick('family (A)'), tick('family (B)', ORANGE)]); out(fig, 'steps_b')


def fig_branches():
    """the endpoint formula beyond the first point of the orbit of -1"""
    D = load('branches'); t0, t2 = float(D['t0']), float(D['t2']); fig, ax = panel(w=4.9, h=3.15, rows=2); x = np.geomspace(1e-3, 0.04, 100); k = D['t'] < 0.044; g = float(D['gamma']); V = [ax.plot([q, q], [-0.2, 0.6], **refer(DOT))[0] for q in (t0, t2)]
    G, = ax.plot(x, g * x, **refer(DASH, 1.6, GREEN)); E, = ax.plot(np.r_[D['ta'][D['ta'] > 1e-3], D['tb']], np.r_[D['pa'][D['ta'] > 1e-3], D['pb']], **back(BLUE, 6.0)); F, = ax.plot(D['tb'], D['pa2'], **main(ORANGE, 1.6, 2.6, SHORT))
    ax.plot(D['t'][k], D['dev'][k], **main(BLUE, 1.8)); ax.set_xscale('log'); ax.set_xlim(9.4e-4, 0.042); ax.set_ylim(-0.015, 0.5)
    ax.xaxis.set_major_locator(FixedLocator([1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 4e-2])); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: '$%g$' % v)); ax.xaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_minor_locator(FixedLocator([3e-3, 4e-3, 6e-3, 7e-3, 8e-3, 9e-3, 3e-2]))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2)); ax.set_xlabel('$t$'); ax.set_ylabel(r'$h(-1+t)/(\kappa t^\beta)-1$')
    text(ax, 'formula with one term', (0.34, 0.93)); text(ax, 'two terms', (0.774, 0.93)); tag(ax, '$t_0$', (t0, 0.40), (-3.0, 0), 'right'); tag(ax, '$t_2$', (t2, 0.40), (-3.0, 0), 'right')
    note(ax, 'first term\nalone', 0.0222, (0.778, 0.095), F); note(ax, r'$\gamma t$', 0.034, (0.945, 0.36), G)
    legend(ax, [line('computed', lw=1.8), wide('exact formula'), dash('$t_0$ and $t_2$', GRAY, DOT)], [dash('first term of the formula', ORANGE, SHORT, 1.6), dash(r'first-order term $\gamma t$', GREEN, DASH, 1.6)]); out(fig, 'branches')


def fig_section():
    """the plane z = 27: crossings, stable leaves, the transversal"""
    D = load('section'); fig, ax = panel(w=4.6, h=4.4, left=0.60, right=0.14, bottom=0.47, rows=2); c = D['cross']; s = D['s']; e = np.array(D['dT']) * float(D['SE']); pale = mix(TEAL, '#FFFFFF', 0.72)
    X, = ax.plot(c[:, 0], c[:, 1], ls='', marker='o', ms=2.2, mfc=BLUE, mec='none', zorder=2.5)          # the crossings are so close together that they form two arcs
    L = [ax.plot(D['leaf%d' % i][:, 0], D['leaf%d' % i][:, 1], **(main(RED, 1.7, 2) if abs(s[i]) < 1e-9 else refer('-', 1.0, pale)))[0] for i in range(len(s))]
    T, = ax.plot([-e[0], e[0]], [-e[1], e[1]], color=PURPLE, lw=1.7, zorder=3, solid_capstyle='butt')
    ax.set_xlim(-14.5, 14.5); ax.set_ylim(-13.5, 13.5); ticks(ax.xaxis, [-10, -5, 0, 5, 10], '%d', 1); ticks(ax.yaxis, [-10, -5, 0, 5, 10], '%d', 1); ax.set_xlabel('$x$'); ax.set_ylabel('$y$')
    leaf = lambda v: L[int(np.argmin(np.abs(s - v)))]; SECTION(ax, X, leaf(0.0), leaf(0.4), T, 'curve $\\Sigma_0$', r'$\mathsf{E}$', r'$\mathsf{T}$')
    legend(ax, [line('crossings of $z=27$', lw=2.2), line('stable leaves', pale, lw=1.2)], [line('curve $\\Sigma_0$', RED), line(r'transversal $\mathsf{T}$ from $\mathsf{E}$ to $-\mathsf{E}$', PURPLE)])
    if '--test' in sys.argv: inspect(fig, 'section')
    with plt.rc_context({'text.usetex': True, 'text.latex.preamble': ''}): fig.savefig('figs/section.pdf', backend='pdf')          # too many dots for the pgf backend
    done.append(('section', fig))


def fig_fit():
    """residuals of the fit of the map; the roof and the integral of z"""
    D = load('fit'); fig, ax = panel(w=5.7, h=2.50); s, v = D['s'], 1e7 * D['df']
    ax.plot([-1, 2], [0, 0], **refer('-', 0.8, z=1.0)); b, = ax.plot(s, v, **back(BLUE, 4.6)); o, = ax.plot(*pieces(D['so'], 1e7 * D['dfo'], 0.007, s, v), **main(BLUE, 1.5))
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-4, 4); ticks(ax.xaxis, [0, 0.2, 0.4, 0.6, 0.8, 1], '%.1f', 0.05); ticks(ax.yaxis, [-4, -2, 0, 2, 4], '%d', 0.5); ax.set_xlabel('$s$'); ax.set_ylabel(r'$10^{7}\,(f_L(s)-f(s))$'); FIT(ax, b, o)
    legend(ax, [wide('$1401$ points used in the fit'), line('$400$ other points', lw=1.5)]); out(fig, 'fit_a')
    for q, nm, lab, lim, tk, mi in (('r', 'fit_b', '$r_L(s)$ (time units)', (0.5, 1.5), [0.6, 0.8, 1.0, 1.2, 1.4], 0.1), ('Z', 'fit_c', '$Z_L(s)$', (16, 23), [16, 18, 20, 22], 0.5)):
        fig, ax = panel(h=2.40); X, V = np.r_[D['sz'], D['sl']], np.r_[D[q + 'z'], D[q]]; l, = ax.plot(X, V, **main()); ax.plot(D['s'], D[q + 'm'], **back(ORANGE)); ax.set_xlim(-0.025, 1.025); ticks(ax.xaxis, [0, 0.2, 0.4, 0.6, 0.8, 1], '%.1f', 0.05)
        ax.set_ylim(*lim); ticks(ax.yaxis, tk, '%.1f' if q == 'r' else '%d', mi)
        if q == 'r': note(ax, 'logarithmic\nsingularity at $s=0$', (0.002, 1.36), (0.55, 0.84), l); note(ax, 'fitted function $r_L$', 0.42, (0.645, 0.45), l)
        else: note(ax, 'steep, but bounded\nat $s=0$', (0.002, 21.55), (0.54, 0.84), l); note(ax, 'fitted function $Z_L$', 0.42, (0.645, 0.45), l)
        ax.set_xlabel('$s$'); ax.set_ylabel(lab); legend(ax, [line('$%s_L$' % q), wide('computed values of $%s$' % q, ORANGE)]); out(fig, nm)


ALL = [fig_model, fig_endpoint, fig_orbitsing, fig_derivs, fig_taylor, fig_cusps, fig_local, fig_orders, fig_lamfour, fig_corr, fig_rho, fig_steps, fig_branches, fig_section, fig_fit]
if __name__ == '__main__':
    os.chdir(HERE); os.makedirs('figs', exist_ok=True); W = [a for a in sys.argv[1:] if not a.startswith('-')]
    for f in ALL:
        if not W or f.__name__[4:] in W: f(); print(f.__name__, 'done')
    for name, fig in done: plt.close(fig)
    if '--test' in sys.argv: aims()
