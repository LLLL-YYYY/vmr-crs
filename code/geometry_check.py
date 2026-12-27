"""Validate exact Gaussian rank-reversal identity numerically, not predictive performance."""
import numpy as np, csv
from pathlib import Path
from scipy.integrate import quad
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[1]
rng=np.random.default_rng(92612)
rows=[]
for ds,dims in [('EMOTIONS',(8,64)),('YEAST',(79,24)),('balanced',(32,32)),('asymmetric',(2,128))]:
    n=100000; hits=np.zeros(2); moments=np.zeros(2)
    # A=z-y and B=2x-y-z are independent with covariance 2I and 6I.
    for _ in range(n//1000):
        a=rng.normal(0,np.sqrt(2),(1000,sum(dims)))
        b=rng.normal(0,np.sqrt(6),a.shape)
        d=np.column_stack([(a[:,:dims[0]]*b[:,:dims[0]]).sum(1),(a[:,dims[0]:]*b[:,dims[0]:]).sum(1)])
        for v in range(2):
            hits[v]+=np.sum(np.sign(d.sum(1))!=np.sign(d[:,1-v]))
            moments[v]+=np.sum(d[:,v]**2)
    for v in range(2):
        a,b=dims[1-v]/2,dims[v]/2
        expected=quad(lambda u: np.arccos(np.sqrt(u))/np.pi*beta.pdf(u,a,b),0,1,epsabs=1e-10)[0]
        observed=hits[v]/n
        rows.append(dict(case=ds,removed_view=v,dimension=dims[v],expected_flip=expected,observed_flip=observed,mc_se=np.sqrt(expected*(1-expected)/n),expected_variance=12*dims[v],observed_second_moment=moments[v]/n,n=n))
        assert abs(expected-observed)<5*np.sqrt(expected*(1-expected)/n)
with (ROOT/'results/gaussian_check.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('Gaussian exact-law simulation: all 8 tests within five Monte Carlo standard errors')
