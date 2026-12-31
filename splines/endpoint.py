"""The constant kappa of the endpoint law of f_L, with the enclosure of h(0) certified in the companion paper (Section 10.2)."""
import numpy as np, json, sys
from numpy.polynomial import chebyshev as C
sys.path.insert(0, '../model'); import model_np as M
W=np.fromfile('../data/density/w_1048576.bin'); N=len(W)-1; d=2.0/N; W=W/(d*W.sum())
al=M.AL; beta=1/al-1; h0=W[N//2]; G10=M.G1(0.0)
kappa=h0/(al*G10**(1/al))
print("alpha=%.10f 1/alpha=%.7f beta=%.7f  h(0)=%.7f G'(0)=%.12f kappa=%.6f"%(al,1/al,beta,h0,G10,kappa))
# certified enclosure of h(0) from the companion paper: |h-w|_inf <= V(h-w)/2
C_=json.load(open('../data/density/certified.json'))
import re
Vd=float(re.findall(r'[0-9.eE+-]+',C_['Vdiff'])[0]); print("certified V(h-w) <= %.4e  => h(0) in [%.6f, %.6f]"%(Vd,h0-Vd/2,h0+Vd/2))
kap_lo=(h0-Vd/2)/(al*G10**(1/al)); kap_hi=(h0+Vd/2)/(al*G10**(1/al)); print("kappa in [%.5f, %.5f]"%(kap_lo,kap_hi))
j=np.arange(1,N//2); t=j*d; h=W[j]
ratio=h/(kappa*t**beta)
sel=np.unique(np.round(np.logspace(0,np.log10(N//2-1),60)).astype(int))
for tt in [1e-5,1e-4,1e-3,1e-2,0.1,0.3]:
    k=int(round(tt/d)); print("t=%.0e  h=%.4e  ratio=%.6f  (ratio-1)/t=%.4f"%(k*d,W[k],W[k]/(kappa*(k*d)**beta),(W[k]/(kappa*(k*d)**beta)-1)/(k*d)))
json.dump(dict(alpha=al,beta=beta,h0=h0,G10=G10,kappa=kappa,kappa_lo=kap_lo,kappa_hi=kap_hi),open('../splines_results/endpoint.json','w'),indent=1)
