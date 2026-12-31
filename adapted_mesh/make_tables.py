"""Tables of the paper as LaTeX files, written from the stored results in data/."""
import json, pathlib, numpy as np
from math import log
HERE = pathlib.Path(__file__).resolve().parent; DATA = HERE/'data'
J = lambda n: json.load(open(DATA/(n + '.json')))


def sci(v, d=3):
    """LaTeX form of a number: mantissa with d significant digits times a power of ten"""
    m, e = ('%.*e' % (d - 1, v)).split('e'); return '$%s$' % m if int(e) == 0 else '$%s\\cdot10^{%d}$' % (m, int(e))


def num(v, d=3):
    """like sci, but plain decimals for numbers between 0.001 and 10000"""
    if 1e-3 <= abs(v) < 1e4:
        p = max(d - 1 - int(np.floor(np.log10(abs(v)))), 0); return '$%.*f$' % (p, v)
    return sci(v, d)


def table(name, caption, label, spec, head, rows, pos='t', size=r'\small'):
    r"""size may also contain \setlength{\tabcolsep}{...} for a table that is too wide with the column distance of the paper"""
    s = '\\begin{table}[%s]\n\\caption{%s}\\label{%s}\n\\centering%s\n\\begin{tabular}{%s}\n\\toprule\n%s\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}\n\\end{table}\n' % (pos, caption, label, size, spec, head, '\n'.join(rows))
    open('tables/%s.tex' % name, 'w').write(s); return s


def tab_dens():
    C, Q = J('checks')['CV'], J('quotients'); rows = []
    for n in range(4):
        r = [str(n + 1)]
        for f in 'AB':
            v = C[f][n]; q = Q[f][-1][n + 1] if n < 3 else None; r += [['5.22772802', '1.30006555'], ['323.082310', '200.208031'], ['39750.1883', '16144.2409'], [r'1.48839\cdot10^{7}', r'1.77736\cdot10^{6}']][n]['AB'.index(f):'AB'.index(f) + 1]
            assert abs(float(r[-1].replace(r'\cdot10^{', 'e').replace('}', '')) / v[0] - 1) < 5e-6, (r[-1], v[0]); r[-1] = '$' + r[-1] + '$'; r += [sci(v[2], 2), sci(q, 2) if q else '']
        rows.append(' & '.join(r) + r'\\')
    head = ' & \\multicolumn{3}{c}{family (A)} & \\multicolumn{3}{c}{family (B)}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n$n$ & $\\|h^{[n]}\\|_{L^1}$ & change & differences & $\\|h^{[n]}\\|_{L^1}$ & change & differences\\\\'
    table('tab_dens', r"The derivatives $h^{[n]}$ of the invariant density of $f_L$ along the families (A) and (B), computed on the mesh adapted to the orbit of $1$ (floating point). ``Change'': $L^1$ distance between the results for polynomials of degree $10$ with $60$ points of the orbit and of degree $12$ with $76$ points. ``Differences'': $L^1$ distance between $h^{[n]}$ and the central difference of order $n$ of $\eps\mapsto h_\eps$ with step $\delta=1.25\cdot10^{-4}$.",
          'tab:dens', '@{}clllllll@{}'.replace('lllllll', 'llllll'), head, rows)


def tab_derivs():
    D = J('checks')['DF']; S = {'A': ['1.31761950', '-121.946643', '13051.93', r'-2.71\cdot10^{6}', '1.20570315', '-134.033387', '14438.35', r'-2.99\cdot10^{6}'], 'B': ['1.32557266', '-105.867009', '7788.160', r'-7.75\cdot10^{5}', '1.55998924', '-120.925126', '9002.837', r'-9.09\cdot10^{5}']}
    fm = {1: lambda v: '%.8f' % v, 2: lambda v: '%.6f' % v, 3: lambda v: '%.3f' % v, 4: lambda v: (lambda m, e: r'%s\cdot10^{%d}' % (m, int(e)))(*('%.4e' % v).split('e'))}
    f4 = lambda v: (lambda m, e: r'%s\cdot10^{%d}' % (m, int(e)))(*('%.3e' % v).split('e')); rows = []
    for f in 'AB':
        rows.append(r'\multicolumn{7}{@{}l}{\emph{family (%s)}}\\' % f)
        for n in range(1, 5):
            r = [str(n)]
            for q, o in (('lam', 0), ('Lam', 4)): d = D[f]['diff'][q][str(n)]; r += ['$%s$' % fm[n](D[f]['formula'][q][n]), '$%s$' % S[f][o + n - 1], '$%s$' % (f4(d) if n == 4 else fm[n](d))]
            rows.append(' & '.join(r) + r'\\')
        if f == 'A': rows.append(r'\addlinespace')
    head = ' & \\multicolumn{3}{c}{Lyapunov exponent, $\\lambda^{(n)}(0)$} & \\multicolumn{3}{c}{flow exponent, $\\Lambda^{(n)}(0)$}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n$n$ & adapted mesh & splines & differences & adapted mesh & splines & differences\\\\'
    table('tab_derivs', r"Derivatives at $\eps=0$ of the Lyapunov exponent $\lambda$ and of the flow exponent $\Lambda=\lambda/\bar r$ of $f_\eps$ along the families (A) and (B) (floating point). Adapted mesh: the formula of Theorem~\refpart{thm:E}{(i)} with the functions $h^{[n]}$ of Table~\ref{tab:dens}. Splines: the same formula with cubic splines on $32768$ cells of equal length (Appendix~\ref{app:splines}). Differences: for $n=1$ and $n=2$, extrapolated central differences of $\lambda(\eps)$ and $\Lambda(\eps)$ with $\delta=2\cdot10^{-4}$ and $10^{-4}$; for $n=3$, the second difference of the first derivative with $\delta=4\cdot10^{-6}$; for $n=4$, the first difference of the third derivative with $\delta=10^{-6}$.",
          'tab:derivs', '@{}clll@{\\hspace{26pt}}lll@{}', head, rows, size=r'\footnotesize')


def tab_orders():
    R = J('remainder'); A = {'0.3': ('0.6', 4), '0.4': ('0.6', 3), '0.55': ('0.5', 3), '0.65': ('0.6', 2), '0.8': ('0.9', 2), '0.9': ('1', 2)}; rows = []
    for al, (a, m) in A.items():
        p, g = R['runs'][al + 'p'], R['runs'][al + 'g']; fp, fg = R['fits'][al + 'p'], R['fits'][al + 'g']; s3 = lambda v: '%.0f' % v if v >= 100 else '%.1f' % v if v >= 10 else '%.2f' % v if v >= 1 else '%.3f' % v
        rows.append(' & '.join([al, a, str(m), str(p['k']), '%.3f' % (1 / p['alpha']), '%.6f' % p['c'], s3(fp['S']), '%.2f' % (fp['free'][0] / fp['S']), '%g' % g['c'], s3(fg['S']), '%.2f' % (fg['free'][0] / fg['S'])]) + r'\\')
    head = ' & & & & & \\multicolumn{3}{c}{$f^2(1)=p$, $f(p)=-p$} & \\multicolumn{3}{c}{no known relation}\\\\\n\\cmidrule(lr){6-8}\\cmidrule(l){9-11}\n$\\alpha$ & $a$ & $m$ & $k_\\alpha$ & $1/\\alpha$ & $c$ & $S_*$ & $s/S_*$ & $c$ & $S_{\\mathrm{ind}}$ & $s/S_{\\mathrm{ind}}$\\\\'
    table('tab_orders', r"The coefficient of the logarithm in $E(\delta)$, the $L^1$ norm of the difference of order $k_\alpha+1$ in the parameter, for the odd maps $f(s)=-1+as^\alpha+cs^{m\alpha}$ on $(0,1]$ along the family $c(1+\eps)$ (floating point). The number $s$ is the coefficient of $\log(1/\delta)$ in the least squares fit of $E(\delta)\delta^{-1/\alpha}$ by $s\log(1/\delta)+C_1+C_2\delta^{k_\alpha+1-1/\alpha}$, for steps $\delta\le5\cdot10^{-3}$. Columns six to eight: maps for which the orbit of $1$ falls on an orbit of period two, with the predicted coefficient $S_*$ of~\eqref{eq:Sstar}. Columns nine to eleven: other maps, with the heuristic value $S_{\mathrm{ind}}$ of~\eqref{eq:Spred}.",
          'tab:orders', '@{}lcccclrlcrl@{}', head, rows)


def tab_var():
    rows = [r'formula, adapted mesh & $-3.3516934642$ & $-1.4462579536$\\', r'formula, splines & $-3.3516934620$ & $-1.4462579534$\\', r'complex step, splines & $-3.3516934620$ & $-1.4462579534$\\', r'differences, splines & $-3.3516612$ & $-1.4462573$\\', r'\midrule', r'$\max_{n<60}|\partial_\eps C_{\eps,n}|/((n+1)r^n)$ & $0.575$ & $0.256$\\']
    table('tab_var', r"The observable $\phi(s)=s^2$ for $f_L$: $\mu(\phi)=0.097466031$, $\sigma^2(\phi)=0.054012483$, and the decay rate $r=0.60958$ of $\cL$ on even functions of integral zero (floating point). Rows one to four: the derivative $\mathrm d\sigma^2_\eps(\phi)/\mathrm d\eps$ at $\eps=0$ along the families (A) and (B) from the formula of Theorem~\refpart{thm:E}{(iii)}, on the adapted mesh and with cubic splines on $4096$ cells, from the complex step derivative of the discretised problem with splines, and from extrapolated central differences ($\delta=10^{-3}$). Last row: the size of the derivatives of the correlation functions $C_{\eps,n}(\phi,\phi)$ at $\eps=0$ relative to the bound of Theorem~\refpart{thm:E}{(ii)}.",
          'tab:var', 'lll', ' & family (A) & family (B)\\\\', rows)


def tab_quotients():
    Q = J('quotients'); rows = []
    for i, r in enumerate(Q['A']):
        b = Q['B'][i]; rows.append(' & '.join([[r'$2\cdot10^{-3}$', r'$10^{-3}$', r'$5\cdot10^{-4}$', r'$2.5\cdot10^{-4}$', r'$1.25\cdot10^{-4}$'][i]] + [sci(v, 3) for v in r[1:3]] + [num(r[3], 3)] + [sci(v, 3) for v in b[1:3]] + [num(b[3], 3)]) + r'\\')
    head = ' & \\multicolumn{3}{c}{family (A)} & \\multicolumn{3}{c}{family (B)}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n$\\delta$ & $n=1$ & $n=2$ & $n=3$ & $n=1$ & $n=2$ & $n=3$\\\\'
    table('tab_quotients', r"The $L^1$ distance $\|\Delta^{[n]}_\delta-h^{[n]}\|_{L^1}$ between the central difference of order $n$ of $\eps\mapsto h_\eps$ with step $\delta$ and the function $h^{[n]}$ given by the response formulas, for $f_L$ along the families (A) and (B) (adapted mesh, floating point).", 'tab:quotients', '@{}lllllll@{}', head, rows, pos='ht')


def tab_alpha():
    T = J('alpha'); ds = T['deltas']; rows = []
    f3 = lambda v: '$%.2f$' % v if v >= 10 else '$%.6f$' % v if v < 1e-3 else num(v, 3)
    for al in ('0.6', '0.75', '0.9'):
        r = T['rows'][al]; rows.append(' & '.join([al, '%g' % r['a'], {'0.6': '0.667', '0.75': '0.333', '0.9': '0.111'}[al], {'0.6': '2.089', '0.75': '4.045', '0.9': '20.5'}[al]] + [f3(v) for v in r['err']]) + r'\\')
    r = T['rows']['1']; rows.append(' & '.join(['1', '1.5', '0', ''] + [r'\multicolumn{7}{l}{no limit}']) + r'\\'); rows.append(r'\midrule'); rows.append(r'\multicolumn{4}{@{}l}{} & \multicolumn{7}{c}{error divided by $\delta^\beta\log(1/\delta)$}\\'); rows.append(r'\cmidrule(l){5-11}')
    for al in ('0.6', '0.75', '0.9'):
        r = T['rows'][al]; b = 1 / float(al) - 1; rows.append(' & '.join([al, '', '', ''] + ['$%.2f$' % (v / (d ** b * log(1 / d))) for d, v in zip(ds, r['err'])]) + r'\\')
    head = ' & & & & \\multicolumn{7}{c}{$\\|\\Delta_\\delta-h^{[1]}\\|_{L^1}$}\\\\\n\\cmidrule(l){5-11}\n$\\alpha$ & $a$ & $\\beta$ & $\\|h^{[1]}\\|_{L^1}$ & ' + ' & '.join('$10^{%d}$' % round(np.log10(d)) for d in ds) + r'\\'
    table('tab_alpha', r"Exponents $\alpha\ge1/2$: the odd maps with $f(s)=-1+as^\alpha$ on $(0,1]$, along the family $a(1-\eps)$ (floating point). Upper half: the $L^1$ distance between the central difference $\Delta_\delta=(h_\delta-h_{-\delta})/(2\delta)$ and the function $h^{[1]}$ of~\eqref{eq:response}, for $\delta=10^{-2},\dots,10^{-8}$. Lower half: the same numbers divided by the rate $\delta^\beta\log(1/\delta)$ of Theorem~\refpart{thm:D}{(i)}. For $\alpha=1$ there is no derivative; the norms $\|\Delta_\delta\|_{L^1}$ are $4.70$, $9.67$, $19.8$, $29.1$, $38.8$, $49.7$ and $59.5$.", 'tab:alpha', '@{}lcclccccccc@{}', head, rows, pos='ht', size=r'\footnotesize')


def tab_coeffs(model):
    f = lambda x: r'\texttt{%s}' % x; rows = [r'%d & %s & %s & %s\\' % (k, f(a), f(b), f(c)) for k, (a, b, c) in enumerate(zip(model['f_cheb'], model['r_cheb'], model['Z_cheb']))]
    table('tab_coeffs', r'The coefficients $c_k$, $d_k$ and $e_k$ of $f_L$, $r_L$ and $Z_L$. They are exact decimal numbers.', 'tab:coeffs', '@{}rlll@{}', r'$k$ & \multicolumn{1}{c}{$c_k$} & \multicolumn{1}{c}{$d_k$} & \multicolumn{1}{c}{$e_k$}\\', rows, pos='!t')


def simulations(S, M):
    """tables 10.5 and 10.6, the comparison table, the budget and the number macros.  S: per rho mean and standard error of lambda1 and zbar;
    M: values of the models and derivatives"""
    rho = [27.5, 27.75, 28.0, 28.25, 28.5]; L = np.array(M['Lam']); V = np.array(M['nu']); l = np.array([S[str(r)]['lam'] for r in rho]); z = np.array([S[str(r)]['z'] for r in rho]); rows = []
    for i, r in enumerate(rho): rows.append('$%g$ & $%.6f$ & $%.6f\\pm%.6f$ & $%.1f$ & $%.5f$ & $%.5f\\pm%.5f$ & $%.1f$\\\\' % (r, L[i], l[i, 0], l[i, 1], (l[i, 0] - L[i]) / l[i, 1], V[i], z[i, 0], z[i, 1], (z[i, 0] - V[i]) / z[i, 1]))
    head = r'$\rho$ & $\Lambda(\rho)$ & $\lambda_1$, simulation & dev. & $\nu(\rho)$ & $\bar z$, simulation & dev.\\'
    table('tab_rho', r"The exponent $\Lambda(\rho)$ and the mean $\nu(\rho)$ of the fitted models (floating point), and the largest Lyapunov exponent $\lambda_1$ and the mean $\bar z$ of $z$ from simulations of the Lorenz flow (mean and one standard error; %s time units for each $\rho$). The columns ``dev.'' give the difference between simulation and model in units of the standard error." % S['time'], 'tab:rho', '@{}lllrllr@{}', head, rows)
    sec = lambda a: a[4] - a[0]; ssec = lambda s: float(np.hypot(s[0], s[4])); sd = lambda a: (a[4] - 2 * a[2] + a[0]) / 0.25; ssd = lambda s: float(np.sqrt(s[4] ** 2 + 4 * s[2] ** 2 + s[0] ** 2)) / 0.25
    D = M['deriv']; q = lambda v, d: '$%.*f$' % (d, v)
    rows = [' & '.join(['formula, interpolated family', q(D['Lam'][1], 9), q(D['Lam'][2], 8), q(D['nu'][1], 7), q(D['nu'][2], 7)]) + r'\\', ' & '.join([r'formula, data near $\rho=28$', q(M['near'][0], 9), '', q(M['near'][1], 7), '']) + r'\\',
            r'differences & $0.024290046$ & $-0.00171727$ & $1.0028628$ & $0.0040010$\\', r'quartic & $0.024290006$ & $-0.00171726$ & $1.0028629$ & $0.0040010$\\', r'\midrule',
            ' & '.join(['models', q(sec(L), 7), q(sd(L), 6), q(sec(V), 6), q(sd(V), 5)]) + r'\\', ' & '.join(['simulations', q(sec(l[:, 0]), 6), q(sd(l[:, 0]), 5), q(sec(z[:, 0]), 5), q(sd(z[:, 0]), 4)]) + r'\\', ' & '.join(['standard error', q(ssec(l[:, 1]), 6), q(ssd(l[:, 1]), 5), q(ssec(z[:, 1]), 5), q(ssd(z[:, 1]), 4)]) + r'\\']
    table('tab_rhoderiv', r"Derivatives with respect to $\rho$ at $\rho=28$. Row one: the response formulas of Theorems~\ref{thm:D} and~\ref{thm:E} along the interpolated family. Row two: the response formula with the velocity of the map computed from data at $\rho=27.98$, $27.99$, $28.01$ and $28.02$ only. Rows three and four: extrapolated central differences along the interpolated family ($\delta=0.05$ and $0.025$), and the derivatives at $28$ of the quartic polynomial through the five model values. Rows five to seven: the secant over $[27.5,28.5]$ in the columns of first derivatives and the second difference with step $0.5$ in the columns of second derivatives, for the models and for the simulations of Table~\ref{tab:rho}, with the standard error of the simulations.",
          'tab:rhoderiv', '@{}lllll@{}', r' & $\Lambda^{\prime}(28)$ & $\Lambda^{\prime\prime}(28)$ & $\nu^{\prime}(28)$ & $\nu^{\prime\prime}(28)$\\', rows)
    dv = [(sec(l[:, 0]) - sec(L)) / ssec(l[:, 1]), (sd(l[:, 0]) - sd(L)) / ssd(l[:, 1]), (sec(z[:, 0]) - sec(V)) / ssec(z[:, 1]), (sd(z[:, 0]) - sd(V)) / ssd(z[:, 1])]
    c = lambda v: (lambda m, e: '%s\\cdot10^{%d}' % (m, int(e)))(*('%.1e' % v).split('e'))
    rows = [r'statistical error of the simulations & $%s$ & $%s$ (secant)\\' % (c(l[2, 1]), c(ssec(l[:, 1]))), r'truncation error of the Taylor method & $<10^{-7}$ & $<10^{-7}$\\', r'discretisation of $\cL$ (degree and mesh) & $10^{-15}$ & $<10^{-12}$\\', r'least squares fit (degrees $27$, $31$, $35$) & $1.9\cdot10^{-8}$ & $3.2\cdot10^{-7}$\\', r'interpolation in $\rho$ (formula against quartic) & & $4\cdot10^{-8}$\\', r'interpolation in $\rho$ (formula against data near $28$) & & $7\cdot10^{-8}$\\',
            r'certified enclosure for $f_L$ (width) & $1.5\cdot10^{-7}$ & \\', r'curvature (tangent against secant) & & $2.6\cdot10^{-5}$, accounted for\\', r'quotient map and foliation & not estimated & not estimated\\', r'\midrule', r'models minus simulations at $\rho=28$ & $(%.1f\pm%.1f)\cdot10^{-5}$ & $(%.1f\pm%.1f)\cdot10^{-5}$ (secants)\\' % (1e5 * (L[2] - l[2, 0]), 1e5 * l[2, 1], 1e5 * (sec(L) - sec(l[:, 0])), 1e5 * ssec(l[:, 1]))]
    table('tab_budget', r'Error budget at $\rho=28$. Column two: effect on $\Lambda(28)$; column three: effect on the slope $\mathrm d\Lambda/\mathrm d\rho$ or on its comparison with the simulations.', 'tab:budget', '@{}lll@{}', r'source & on $\Lambda(28)$ & on the slope\\', rows, pos='ht')
    rows = [r'mean return time & $[0.751073758,\,0.751073774]$ & $0.751078\pm0.000007$ & & \\', r'largest exponent & $[0.90563248,\,0.90563263]$ & $0.905642\pm0.000021$ & $%.6f\pm%.6f$ & $0.905630\pm0.00005$\\' % tuple(l[2]), r'mean of $z$ & $[23.5498960,\,23.5498968]$ & $23.54983\pm0.00013$ & $%.5f\pm%.5f$ & \\' % tuple(z[2])]
    table('tab_compare', r"Certified values for $f_L$ from~\cite{A-Th26} and direct simulations of~\eqref{eq:lorenz} at $\rho=28$. Runge--Kutta: order four, step $5\cdot10^{-4}$, $3200$ batches of $2\cdot10^4$ returns in three independent runs. Taylor: order $12$, step $0.02$, the simulations of Table~\ref{tab:rho}. Mean and one standard error. The last column is the value of~\cite{A-Viswanath04} from periodic orbits, with its estimated error.",
          'tab:compare', '@{}lllll@{}', r'quantity & certified for $f_L$ & Runge--Kutta & Taylor & \cite{A-Viswanath04}\\', rows, pos='!ht', size=r'\footnotesize\setlength{\tabcolsep}{5.2pt}')
    mac = dict(Nsimslope='%.6f' % sec(l[:, 0]), Nsimslopese='%.6f' % ssec(l[:, 1]), Nsimzslope='%.5f' % sec(z[:, 0]), Nsimzslopese='%.5f' % ssec(z[:, 1]), Nsimcurv='%.5f' % sd(l[:, 0]), Nsimcurvse='%.5f' % ssd(l[:, 1]), Nmodcurv='%.6f' % sd(L), Nmodslope='%.6f' % sec(L), Nsimtime=S['time'])
    open('tables/nums_sim.tex', 'w').write(''.join('\\newcommand{\\%s}{%s}\n' % kv for kv in mac.items())); return dict(dev_lam=((l[:, 0] - L) / l[:, 1]).tolist(), dev_z=((z[:, 0] - V) / z[:, 1]).tolist(), dev_deriv=dv, macros=mac)


if __name__ == '__main__':
    import os; os.chdir(HERE); os.makedirs('tables', exist_ok=True)
    tab_dens(); tab_derivs(); tab_orders(); tab_var(); tab_quotients(); tab_alpha(); tab_coeffs(json.load(open(HERE.parent/'model/model.json'))); q = J('rho'); simulations(q['S'], q['M']); print(sorted(os.listdir('tables')))
