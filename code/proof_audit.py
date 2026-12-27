import itertools
import numpy as np
from selectors_mvml import gated_order
rng=np.random.default_rng(17)
# Exhaust all kept/discarded patterns up to 8 features and every budget.
nchecks=0
for d in range(1,9):
 for membership in itertools.product([0,1],repeat=d):
  k=[i for i,v in enumerate(membership) if v];r=[i for i,v in enumerate(membership) if not v]
  for b in range(1,d+1):
   t=set(range(b));s=set((k+r)[:b])
   assert len(t-s)==len(s-t)==min(len(set(r)&t),len(set(k)-t))
   nchecks+=1
print('Stable-partition checks:',nchecks)
# A non-diagonal covariance model: compare conditional angular probability with direct sign disagreement.
N=150000;d=8
M=rng.normal(size=(d,d));S=M@M.T+np.eye(d);std=np.sqrt(np.diag(S));S=S/std[:,None]/std[None,:]
A=rng.multivariate_normal(np.zeros(d),2*S,N);B=rng.multivariate_normal(np.zeros(d),6*S,N)
P=np.diag([1]*3+[0]*5);ap=A@P
corr=np.einsum('ni,ij,nj->n',A,S,ap)/np.sqrt(np.einsum('ni,ij,nj->n',A,S,A)*np.einsum('ni,ij,nj->n',ap,S,ap))
theory=np.mean(np.arccos(np.clip(corr,-1,1))/np.pi)
d1=(ap*B).sum(1);d2=((A-ap)*B).sum(1);D=d1+d2
observed=np.mean(D*d1<0)
assert abs(theory-observed)<5*np.sqrt(theory*(1-theory)/N)
theory_cov=12*np.sum(S[:3,3:]**2);observed_cov=np.cov(d1,d2,ddof=0)[0,1]
assert abs(theory_cov-observed_cov)<.5
print('Dependent Gaussian angle:',theory,observed,'; covariance:',theory_cov,observed_cov)
