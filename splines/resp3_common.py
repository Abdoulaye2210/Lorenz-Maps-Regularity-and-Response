"""The map f_L and the families (A) and (B) of Section 10.3."""
import numpy as np, json
from lorenzmap2 import Model, Colloc3
m = json.load(open('../model/model.json'))
cf = np.array([float(x) for x in m['f_cheb']]); cr = np.array([float(x) for x in m['r_cheb']]); cz = np.array([float(x) for x in m['Z_cheb']])
LU = (-11 + np.sqrt(1201.0)) / 2; AL = (8 / 3) / LU; CL = 1 / LU
ETA = 1e-30
def model(fam, e):
    if fam == 'A': return Model(cf * (1 - e), AL, cr, CL, cz)
    return Model(cf, AL + e, cr, CL, cz)
