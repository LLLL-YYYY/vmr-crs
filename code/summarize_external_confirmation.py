"""Verify fold parity, summarize external Corel5K and released 2026 BSHG.
Nadeau-Bengio corrected resampled t intervals: variance factor 1/N + 1/9.
Holm correction separately across the 20 Corel and eight BSHG contrasts.
"""
from pathlib import Path
import csv,json
import numpy as np
import pandas as pd
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results'; P=ROOT/'paper'
M=['AP','Cov','HL','RL']; SIGN=np.array([1,-1,-1,-1])
def contrasts(dataset,vm,base,nfold):
    assert len(vm)==len(base)==nfold
    a=vm.sort_values(['fold'] if 'seed' not in vm else ['seed','fold'])[M].to_numpy()
    b=base.sort_values(['fold'] if 'seed' not in base else ['seed','fold'])[M].to_numpy()
    delta=(a-b)*SIGN;out=[]
    for j,m in enumerate(M):
        x=delta[:,j]; mu=x.mean(); se=x.std(ddof=1)*np.sqrt(1/nfold+1/9)
        stat=mu/se if se>0 else 0
        p=2*t.sf(abs(stat),nfold-1) if se>0 else (1.0 if mu==0 else 0.0)
        ci=t.ppf(.975,nfold-1)*se
        out.append(dict(dataset=dataset,baseline=str(base.method.iloc[0]),metric=m,n=nfold,vmr_mean=a[:,j].mean(),baseline_mean=b[:,j].mean(),signed_difference=mu,ci_low=mu-ci,ci_high=mu+ci,p=p))
    return out
def holm(rows):
    vals=np.asarray([q['p'] for q in rows]); order=vals.argsort(); adj=np.empty(len(rows))
    adj[order]=np.minimum(1,np.maximum.accumulate(vals[order]*(len(vals)-np.arange(len(vals)))))
    for r,p in zip(rows,adj):r['p_holm']=p
    return pd.DataFrame(rows)
def table(name,rows):
    (P/name).write_text(r'\begin{tabular}{llrrrr}'+'\n'+r'\toprule'+'\n'+r'Dataset & Method & AP $\uparrow$ & Cov $\downarrow$ & HL $\downarrow$ & RL $\downarrow$ \\'+'\n'+r'\midrule'+'\n'+'\n'.join(' & '.join([ds,arm]+[f'{v:.4f}' for v in nums])+r' \\' for ds,arm,nums in rows)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')
corel=pd.read_csv(R/'corel_external_folds.csv')
cs=json.loads((R/'corel_external_selections.json').read_text())
assert len(corel)==len(cs)==60
assert sorted(sum([r['test_ids'] for r in cs if r['method']=='VMR'],[]))==list(range(4999))
for f in range(10):
 a=[r for r in cs if r['fold']==f]; assert len(a)==6
 assert all(r['test_ids']==a[0]['test_ids'] and len(set(r['features']))==323 for r in a)
rows=[]; ct=[]
for arm in ['VMR','Flat Relief','No gate','Marginal','Ridge rank','Group-sparse rank']:
 b=corel[corel.method==arm]
 ct.append(('Corel5K-3' if arm=='VMR' else '',arm,b[M].mean().tolist()))
 if arm!='VMR':rows+=contrasts('Corel5K-3',corel[corel.method=='VMR'],b,10)
c=holm(rows);c.to_csv(R/'corel_external_paired.csv',index=False);table('corel_external_table.tex',ct)
rows=[];bt=[]
for ds in ['EMOTIONS','YEAST']:
 a=pd.read_csv(R/f'{ds}_confirm_folds.csv');a=a[a.method=='VMR']
 b=pd.read_csv(R/f'{ds}_bshg_repeat_folds.csv')
 aa=json.loads((R/f'{ds}_confirm_selections.json').read_text()); bb=json.loads((R/f'{ds}_bshg_repeat_selections.json').read_text())
 ids={(x['seed'],x['fold']):x['test_ids'] for x in aa if x['method']=='VMR'}
 assert len(bb)==len(a)==len(b)==50 and all(x['test_ids']==ids[(x['seed'],x['fold'])] and len(set(x['features']))==(15 if ds=='EMOTIONS' else 21) for x in bb)
 bt.extend([(ds,'VMR',a[M].mean().tolist()),('','BSHG (default)',b[M].mean().tolist())])
 rows+=contrasts(ds,a,b,50)
d=holm(rows);d.to_csv(R/'bshg_repeat_paired.csv',index=False);table('bshg_table.tex',bt)
print('Corel core 60 matched records, BSHG 100 matched records verified.')
print('Corel contrasts\n',c.to_string(index=False))
print('BSHG contrasts\n',d.to_string(index=False))
print('BSHG VMR favorable:',sum(d.signed_difference>0),'/',len(d),'; corrected Holm significant in VMR direction:',sum((d.signed_difference>0)&(d.p_holm<.05)))
