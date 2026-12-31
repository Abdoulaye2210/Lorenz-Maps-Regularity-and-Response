"""Statistics of the simulations of the Lorenz flow (batch means and standard errors)."""
import numpy as np, json, os
def load(fn):
    R = []
    for l in open(fn):
        if l.startswith('batch'):
            p = l.split(); R.append([float(p[3]), float(p[5]), float(p[7])])
    return np.array(R)
L = '../data/simulation/rho28/'; Rh = '../data/simulation/'
S = {'28.0': np.vstack([load(L + 'lstats_h5e-4.txt'), load(L + 'long_A.txt'), load(L + 'long_B.txt')]),
     '27.5': np.vstack([load(Rh + 'sim_27.5.txt'), load(Rh + 'sim_27.5_b.txt')]),
     '28.5': np.vstack([load(Rh + 'sim_28.5.txt'), load(Rh + 'sim_28.5_b.txt')])}
out = {}
for r, X in S.items():
    n = len(X); m = X.mean(0); se = X.std(0, ddof=1) / np.sqrt(n); out[r] = [n, list(m), list(se)]
    print('rho %s  n=%d  meanret %.7f+-%.1e  lambda1 %.7f+-%.1e  meanz %.5f+-%.1e' % (r, n, m[0], se[0], m[1], se[1], m[2], se[2]))
json.dump(out, open('../splines_results/sim_stats.json', 'w'), indent=1)
# time step check at rho = 28: step 1e-3 against step 5e-4
X = load(L + 'sim_28_h1e-3.txt'); m = X.mean(0); se = X.std(0, ddof=1) / np.sqrt(len(X))
print('step 1e-3, %d batches: lambda1 %.7f+-%.1e ; difference from step 5e-4: %.1e +- %.1e' % (
      len(X), m[1], se[1], m[1] - out['28.0'][1][1], np.hypot(se[1], out['28.0'][2][1])))
