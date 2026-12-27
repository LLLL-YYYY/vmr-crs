"""Rebuild paper tables, figure and exploratory matched-fold analysis."""
from pathlib import Path
import csv,json,math
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]; res=R/'results'; pap=R/'paper'
metrics=['AP','Cov','HL','RL']; arms=['VMR','Flat Relief','No gate','Marginal','Ridge rank','Singleton projection','All features']
datasets=['EMOTIONS','YEAST']
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
 with p.open('w',newline='') as f:
  c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
def line(a):return ' & '.join(map(str,a))+r' \\'+'\n'
def tab(header, rows):
 return r'\begin{tabular}{l'+'r'*(len(header)-1)+'}\n'+r'\toprule'+'\n'+line(header)+r'\midrule'+'\n'+''.join(line(row) for row in rows)+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'
def write(name,content):(pap/name).write_text(content)
local=json.load(open(res/'vmrcrs_v1.json'))
rows=[]
for r in local:
 vals=[]
 for m in metrics:
  v,p=r['summary'][m]['mean'],r['sehfs'][m]
  vals.append(f'{v:.4f} / {p:.3f}')
 rows.append([r['dataset']+('*' if r['dataset'] in ['YEAST','IAPRTC12'] else ''),*vals])
write('archive_table.tex',tab(['Dataset','AP $\\uparrow$','Cov $\\downarrow$','HL $\\downarrow$','RL $\\downarrow$'],rows))
ab=json.load(open(res/'ablation_merged.json'));rows=[]
for r in local:
 for v in ('A1_flat','A2_nored'):
  q=next(s for s in ab if s['dataset']==r['dataset'] and s['variant']==v)
  vals=[(1 if m=='AP' else -1)*(r['summary'][m]['mean']-q['summary'][m]['mean']) for m in metrics]
  rows.append([r['dataset'],v.replace('A1_flat','Flat').replace('A2_nored','No gate'),*[f'{x:+.4f}' for x in vals]])
write('ablation_table.tex',tab(['Dataset','Control','AP','Cov','HL','RL'],rows))
summary=[]; stats=[]; geo=[]
for ds in datasets:
 allrows=read(res/f'{ds}_confirm_folds.csv')
 for arm in arms:
  r=[x for x in allrows if x['method']==arm]
  assert len(r)==50
  vals={m:np.array([float(x[m]) for x in r]) for m in metrics}
  seedmean={m:[np.mean([float(x[m]) for x in r if int(x['seed'])==i]) for i in range(5)] for m in metrics}
  summary.append(dict(dataset=ds,method=arm,budget=r[0]['budget'],**{m:vals[m].mean() for m in metrics},**{m+'_seed_sd':np.std(seedmean[m],ddof=1) for m in metrics}))
  if arm not in ['VMR','All features']:
   vmr=[x for x in allrows if x['method']=='VMR']
   assert [(x['seed'],x['fold']) for x in r]==[(x['seed'],x['fold']) for x in vmr]
   for m in metrics:
    d=(1 if m=='AP' else -1)*(np.array([float(x[m]) for x in vmr])-vals[m])
    mu=d.mean();se=np.sqrt((1/len(d)+1/9)*d.var(ddof=1))
    p=2*t.sf(abs(mu/se),len(d)-1) if se>1e-15 else 1.
    q=t.ppf(.975,len(d)-1)*se
    stats.append(dict(dataset=ds,baseline=arm,metric=m,difference=mu,corrected_se=se,ci_low=mu-q,ci_high=mu+q,p=p))
 g=read(res/f'{ds}_geometry.csv')
 for v in sorted(set(x['view'] for x in g)):
  q=[x for x in g if x['view']==v]
  geo.append(dict(dataset=ds,view=v,dimension=q[0]['dim'],variance=np.mean([float(x['variance']) for x in q]),covariance_share=np.mean([float(x['cov_with_total'])/float(x['total_variance']) for x in q]),flip=np.mean([float(x['flip']) for x in q])))
pvals=np.array([x['p'] for x in stats]);idx=np.argsort(pvals); adj=np.empty(len(pvals));adj[idx]=np.minimum(1,np.maximum.accumulate(pvals[idx]*(len(pvals)-np.arange(len(pvals)))))
for r,p in zip(stats,adj):r['holm_p']=p
save(res/'confirmation_means.csv',summary);save(res/'matched_corrected_tests.csv',stats);save(res/'geometry_summary.csv',geo)
rows=[[r['dataset'] if r['method']=='VMR' else '',r['method'],r['budget'],*[f"{r[m]:.4f}" for m in metrics]] for r in summary]
write('confirmation_table.tex',tab(['Dataset','Method','$b$','AP','Cov','HL','RL'],rows))
rows=[]
for ds in datasets:
 for r in [x for x in stats if x['dataset']==ds and x['metric']=='AP']:
  rows.append([ds if r['baseline']=='Flat Relief' else '',r['baseline'],f"{r['difference']:+.4f}",f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",f"{r['holm_p']:.3f}"])
write('stats_table.tex',tab(['Dataset','Control','AP gain','95\\% interval','Holm $p$'],rows))
write('geometry_table.tex',tab(['Dataset','View','$d_v$','$\\widehat{\\mathrm{Var}}$','Cov. share','Flip'],[[r['dataset'],int(r['view'])+1,r['dimension'],f"{r['variance']:.1f}",f"{r['covariance_share']:.3f}",f"{r['flip']:.3f}"] for r in geo]))
g=read(res/'gaussian_check.csv')
write('gaussian_table.tex',tab(['Case','Omitted $d_v$','Theory','Observed','MC s.e.'],[[r['case'],r['dimension'],f"{float(r['expected_flip']):.4f}",f"{float(r['observed_flip']):.4f}",f"{float(r['mc_se']):.4f}"] for r in g]))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(8.2,3.0),layout='constrained')
for ax,ds in zip(axs,datasets):
 q=[r for r in geo if r['dataset']==ds]
 th=[float(r['expected_flip']) for r in g if r['case']==ds]
 xx=np.arange(len(q));ax.bar(xx-.17,th,.34,color='#285F8F',label='Isotropic Gaussian')
 ax.bar(xx+.17,[r['flip'] for r in q],.34,color='#D08A38',label='Training-fold triples')
 ax.set_xticks(xx,[f"View {i+1}\n({r['dimension']} dims)" for i,r in enumerate(q)])
 ax.set_title(ds);ax.set_ylim(0,.6);ax.set_ylabel('Ordering disagreement')
axs[0].legend(frameon=False,fontsize=8,loc='upper left')
fig.savefig(pap/'geometry.pdf');plt.close(fig)
print('Matched tests',len(stats),'Holm p<.05',sum(r['holm_p']<.05 for r in stats))
for r in summary:print(r['dataset'],r['method'],*[round(r[m],5) for m in metrics])
for r in geo:print(r)
