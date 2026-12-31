"""||h^(4)||_{L^1} of the density of f_L from quintic spline collocation, N = 4096, ..., 65536 (floating point)."""
import numpy as np, json
from resp3_common import model
from exact_ops import AnColloc
out = {}
for N in (4096, 8192, 16384, 32768, 65536):
    P = AnColloc(lambda e: model('A', e), N, k=5); P.setup(r=0.005, M=2)
    h, it = P.density(P.br0); x, c = P.pieces(h.real)
    gx, gw = np.polynomial.legendre.leggauss(6); L = np.diff(x); good = L > 0
    t = 0.5 * L[good][:, None] * (gx[None, :] + 1); w = 0.5 * L[good][:, None] * gw[None, :]
    nrm = []
    for j in range(1, 5):
        cc = c[:, good].copy(); deg = c.shape[0] - 1
        for q in range(j): cc = cc[:-1] * np.arange(deg - q, 0, -1)[:, None]
        v = cc[0][:, None] * np.ones_like(t)
        for r in range(1, cc.shape[0]): v = v * t + cc[r][:, None]
        nrm.append(float((np.abs(v) * w).sum()))
    out[N] = nrm; print(N, nrm, flush=True)
json.dump(out, open('../splines_results/h4norm.json', 'w'), indent=1)
