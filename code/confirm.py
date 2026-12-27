"""Frozen VMR reconstruction, matched repeat-split comparison and geometry diagnostics."""
import csv, json, hashlib, time, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from run_experiments import load_dataset, mlknn, metrics
from selectors_mvml import relief_select, projection_select
ROOT=Path(__file__).resolve().parents[1]
cfg=json.loads((ROOT/'config/experiment.json').read_text())
SEEDS=[0,1,2,3,4]
ARMS=['VMR','Flat Relief','No gate','Marginal','Ridge rank','Singleton projection','All features']
FILES={'EMOTIONS':'emotions.arff','YEAST':'Yeast.arff'}
def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run(name):
    x,y,labels=load_dataset(ROOT/'data'/FILES[name],cfg['datasets'][name])
    groups=np.repeat(np.arange(len(cfg['datasets'][name]['dimensions'])),cfg['datasets'][name]['dimensions'])
    b=int(np.ceil(x.shape[1]*cfg['budget_fraction']))
    rows=[];geo=[];details=[]
    for seed in SEEDS:
        for fold,(tr,te) in enumerate(KFold(n_splits=10,shuffle=True,random_state=seed).split(x)):
            z=StandardScaler().fit(x[tr]);a=z.transform(x[tr]);t=z.transform(x[te]); yy=y[tr]
            rng=np.random.default_rng(10000+seed*10+fold)
            # Uniform independent triples, rejecting repeated row IDs; conditional on training sample.
            triples=rng.integers(len(tr),size=(2500,3));triples=triples[(triples[:,0]!=triples[:,1])&(triples[:,0]!=triples[:,2])&(triples[:,1]!=triples[:,2])]
            dis=np.column_stack([np.sum((a[triples[:,0]][:,groups==v]-a[triples[:,1]][:,groups==v])**2,axis=1)-np.sum((a[triples[:,0]][:,groups==v]-a[triples[:,2]][:,groups==v])**2,axis=1) for v in np.unique(groups)])
            tot=dis.sum(1)
            for v in np.unique(groups):
                rem=tot-dis[:,v]
                geo.append(dict(dataset=name,seed=seed,fold=fold,view=int(v),dim=int((groups==v).sum()),variance=float(dis[:,v].var()),cov_with_total=float(np.mean((dis[:,v]-dis[:,v].mean())*(tot-tot.mean()))),total_variance=float(tot.var()),flip=float(np.mean(np.sign(tot)!=np.sign(rem))),triples=len(tot)))
            for arm in ARMS:
                tic=time.perf_counter()
                mode={'VMR':'vmr_reconstruction','Flat Relief':'flat_relief','No gate':'relief_no_gate'}.get(arm)
                if mode: s=relief_select(a,yy,groups,b,cfg,mode)
                elif arm=='Marginal':
                    s=np.argsort(-np.sum((a.T@(yy-yy.mean(0)))**2,axis=1),kind='stable')[:b]
                elif arm=='Ridge rank':
                    w=np.linalg.solve(a.T@a+len(a)*0.1*np.eye(a.shape[1]),a.T@(yy-yy.mean(0)))
                    s=np.argsort(-np.sum(w*w,axis=1),kind='stable')[:b]
                elif arm=='Singleton projection': s,_=projection_select(a,yy,groups,b,cfg,False)
                else:s=np.arange(a.shape[1])
                assert len(s)==(a.shape[1] if arm=='All features' else b) and len(set(s))==len(s)
                p=mlknn(a[:,s],yy,t[:,s],cfg); assert np.isfinite(p).all()
                rows.append(dict(dataset=name,seed=seed,fold=fold,method=arm,budget=len(s),n_test=len(te),**metrics(y[te],p),seconds=time.perf_counter()-tic))
                details.append(dict(seed=seed,fold=fold,method=arm,features=s.tolist(),test_ids=te.tolist()))
        print(name,seed,'complete',flush=True)
        write_csv(ROOT/'results'/f'{name}_confirm_folds.csv',rows);write_csv(ROOT/'results'/f'{name}_geometry.csv',geo)
        (ROOT/'results'/f'{name}_confirm_selections.json').write_text(json.dumps(details))
    (ROOT/'results'/f'{name}_source.json').write_text(json.dumps(dict(sha256=hashlib.sha256((ROOT/'data'/FILES[name]).read_bytes()).hexdigest(),shape=x.shape,labels=labels,counts=y.sum(0).tolist()),indent=2))
if __name__=='__main__':run(sys.argv[1])
