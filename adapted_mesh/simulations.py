"""Means and standard errors of the simulations of the Lorenz flow, and the comparison with the models (Tables 10.5, 10.6, E.5, F.2)."""
import sys, json, pathlib, numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); DATA = HERE/'data'; SIM = HERE.parent/'data/simulation_taylor'; KEY = ('27.5', '27.75', '28.0', '28.25', '28.5')


def gather():
    S = {}; A = {r: np.load(SIM/('sim_%g.npy' % float(r))) for r in KEY}; n = min(len(a) for a in A.values())          # the same number of batches for each rho
    for r in KEY: a = A[r][:n]; S[r] = dict(lam=[float(a[:, 0].mean()), float(a[:, 0].std(ddof=1) / n ** .5)], z=[float(a[:, 1].mean()), float(a[:, 1].std(ddof=1) / n ** .5)], n=n)
    m = n; S['time'] = '$%.1f\\cdot10^{%d}$' % (m * 1.5e4 / 10 ** int(np.log10(m * 1.5e4)), int(np.log10(m * 1.5e4))); S['nmin'] = m; return S


if __name__ == '__main__':
    import make_tables; (HERE/'tables').mkdir(exist_ok=True); import os; os.chdir(HERE); S = gather(); q = json.load(open(DATA/'rho_models.json')); M = dict(Lam=q['Lam'], nu=q['nu'], deriv=q['deriv'], near=q['near']); out = make_tables.simulations(S, M); json.dump(dict(S=S, M=M, out=out), open(DATA/'rho.json', 'w')); x = np.array([-0.5, -0.25, 0, 0.25, 0.5])
    np.savez(DATA/'rho.npz', rho=28 + x, Lam=M['Lam'], nu=M['nu'], LamT=M['deriv']['Lam'][:3], nuT=M['deriv']['nu'][:3], LamP=np.polyfit(x, M['Lam'], 4), nuP=np.polyfit(x, M['nu'], 4), sLam=[S[k]['lam'] for k in KEY], snu=[S[k]['z'] for k in KEY])
    print('batches', {k: S[k]['n'] for k in KEY}); print('deviations in standard errors: lambda1', np.round(out['dev_lam'], 2), 'zbar', np.round(out['dev_z'], 2), 'secant and second difference (Lambda, nu)', np.round(out['dev_deriv'], 2)); print(out['macros'])
