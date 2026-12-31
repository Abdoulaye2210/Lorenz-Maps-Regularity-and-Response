"""Response of f_L to fourth order along the families (A) and (B), with exact parameter derivatives
of the discretised operator (exact_ops.py), cubic and quintic spline collocation, on grids of
N = 2048, ..., 131072 cells; L1 distances between grids; comparison with central differences of
eps -> h_eps at N = 8192.  Non-rigorous numerics.
Usage: python exact_resp.py            (writes exact_resp.json and ex_h{n}_{fam}_8192.npy)
       python exact_resp.py resume     (keeps the levels already stored in exact_resp.json)"""
import numpy as np, json, time, os, sys
from resp3_common import model
from exact_ops import AnColloc
from lorenzmap2 import Colloc3

LEV = {3: [2048, 4096, 8192, 16384, 32768, 65536, 131072], 5: [2048, 4096, 8192, 16384, 32768]}
R_CIRCLE, M_CIRCLE, NMAX = 0.005, 32, 4
out = {'r': R_CIRCLE, 'M': M_CIRCLE, 'levels': {}, 'conv': {}}
keep = {}
RESUME = 'resume' in sys.argv[1:] and os.path.exists('../splines_results/exact_resp.json')
if RESUME:
    old = json.load(open('../splines_results/exact_resp.json')); out['levels'].update(old['levels']); out['conv'].update(old['conv'])
def stored(k, N, fam):
    """level already computed, together with its distance to the next level when there is one"""
    key = '%d_%d_%s' % (k, N, fam)
    return RESUME and key in out['levels'] and (key in out['conv'] or N == LEV[k][-1])
for k in (3, 5):
    for N in LEV[k]:
        for fam in 'AB':
            if stored(k, N, fam): continue
            t0 = time.time()
            P = AnColloc(lambda e, fam=fam: model(fam, e), N, k=k); P.setup(r=R_CIRCLE, M=M_CIRCLE)
            res = P.response(nmax=NMAX)
            rec = {kk: res[kk] for kk in ('logdf', 'r', 'Lam', 'L1', 'mu_minus_1', 'iters')}
            out['levels']['%d_%d_%s' % (k, N, fam)] = rec
            keep[(k, N, fam)] = res['h']
            if (k, N // 2, fam) in keep:
                Pa = AnColloc(lambda e, fam=fam: model(fam, e), N // 2, k=k)
                out['conv']['%d_%d_%s' % (k, N // 2, fam)] = [Pa.L1norm(u - v[::2]) for u, v in zip(keep[(k, N // 2, fam)], res['h'])]
                del keep[(k, N // 2, fam)]
            if k == 3 and N == 8192:
                for n in range(1, NMAX + 1): np.save('../splines_results/ex_h%d_%s_8192.npy' % (n, fam), res['h'][n])
                np.save('../splines_results/ex_h0_8192.npy', res['h'][0])
            print('k=%d N=%6d %s lam %s Lam %s L1 %s  %.1fs' % (k, N, fam, ['%.12g' % v for v in res['logdf']],
                  ['%.12g' % v for v in res['Lam']], ['%.9g' % v for v in res['L1']], time.time() - t0), flush=True)
        json.dump(out, open('../splines_results/exact_resp.json', 'w'), indent=1)

# central differences of eps -> h_eps at N = 8192 (standard discretisation, pieces chosen at each eps)
NF = 8192; P = Colloc3(model('A', 0.0), NF); fdout = {}
for fam in 'AB':
    hs = [np.load('../splines_results/ex_h0_8192.npy')] + [np.load('../splines_results/ex_h%d_%s_8192.npy' % (n, fam)) for n in range(1, NMAX + 1)]; h0 = hs[0]
    H = {}
    for dl in (1e-3, 5e-4):
        for kk in (-2, -1, 1, 2): H[(dl, kk)] = Colloc3(model(fam, kk * dl), NF).density().real
    def fd(dl):
        return [(H[(dl, 1)] - H[(dl, -1)]) / (2 * dl), (H[(dl, 1)] - 2 * h0 + H[(dl, -1)]) / dl ** 2,
                (H[(dl, 2)] - 2 * H[(dl, 1)] + 2 * H[(dl, -1)] - H[(dl, -2)]) / (2 * dl ** 3)]
    a, b = fd(1e-3), fd(5e-4)
    Rr = [(4 * b[i] - a[i]) / 3 for i in range(3)]
    fdout[fam] = {'e%d' % (i + 1): P.L1norm(Rr[i] - hs[i + 1]) for i in range(3)}
    fdout[fam].update({'e%d_1e-3' % (i + 1): P.L1norm(a[i] - hs[i + 1]) for i in range(3)})
    print(fam, fdout[fam], flush=True)
out['fd'] = fdout
json.dump(out, open('../splines_results/exact_resp.json', 'w'), indent=1)
print('done')
