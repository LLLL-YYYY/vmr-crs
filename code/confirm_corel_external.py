"""External view-version confirmation: Corel5K from TSIEN.
Only the three shallow original descriptor groups (DenseHue, DenseSift, GIST)
are used; this choice is frozen before any execution. This is NOT the SEHFS
feature schema. All selectors share 10 folds, 20% budget, ML-kNN and preprocessing.
"""
import csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from selectors_mvml import relief_select
from run_experiments import mlknn,metrics
import run_experiments
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config/experiment.json').read_text())
ARMS=['VMR','Flat Relief','No gate','Marginal','Ridge rank','Group-sparse rank']
def fast_knn(query, reference, count, self_query=False):
    # Euclidean distances via BLAS; ties at the kth boundary break on column ID.
    # Rowwise deterministic tie handling, exact top-k for computed distances.
    D=(query**2).sum(1)[:,None]+(reference**2).sum(1)[None,:]-2*(query@reference.T)
    np.maximum(D,0,out=D)
    if self_query: np.fill_diagonal(D,np.inf)
    part=np.argpartition(D,count-1,axis=1)[:,:count]
    kth=np.take_along_axis(D,part,axis=1).max(1)
    out=np.empty((len(query),count),dtype=int)
    for i,limit in enumerate(kth):
        a=np.flatnonzero(D[i]<limit); b=np.flatnonzero(D[i]==limit)
        out[i]=np.r_[a,b[:count-len(a)]]
    return out
def sparse_rank(x,y):
    # Convex multi-output least squares with l2,1 row penalty (smoothed).
    # Fixed 8 IRLS majorization steps, lambda=0.02 on averaged squared loss,
    # epsilon=1e-4. This is a transparent comparator, not a named-paper rerun.
    a=x.T@x/len(x); c=x.T@(y-y.mean(0))/len(x)
    w=np.linalg.solve(a+0.1*np.eye(x.shape[1]),c)
    for _ in range(8):
        penalty=.02/(2*np.sqrt((w*w).sum(1)+1e-8))
        w=np.linalg.solve(a+np.diag(penalty+1e-8),c)
    return (w*w).sum(1)
def main(path):
    z=loadmat(path); names=[str(z['features'][0,i][0]) for i in range(3)]
    views=[z['X'][0,i].astype(float) for i in range(3)]
    x=np.hstack(views); y=z['label'].astype(int)
    assert x.shape==(4999,1612) and y.shape==(4999,260) and np.isin(y,[0,1]).all()
    groups=np.repeat(np.arange(3),[100,1000,512])
    b=int(np.ceil(x.shape[1]*CFG['budget_fraction']))
    run_experiments.neighbors=fast_knn
    rows=[]; details=[]
    source=dict(sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        git_blob='a89c2af569311662acb3770a0839fadaa71ab259',
        url='https://raw.githubusercontent.com/KevinTan10/TSIEN/main/data/corel5k/corel5k_six_view.mat',
        selected_views=names,dimensions=[100,1000,512],shape=x.shape,labels=y.shape[1],label_counts=y.sum(0).tolist(),
        folds=10,split_seed=0,budget=b,arms=ARMS,source_version='TSIEN public 3 shallow descriptor subset; not SEHFS')
    (ROOT/'results'/'corel_external_source.json').write_text(json.dumps(source,indent=2))
    for f,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=0).split(x)):
        sc=StandardScaler().fit(x[tr]); a=sc.transform(x[tr]); t=sc.transform(x[te]); yy=y[tr]
        for arm in ARMS:
            tic=time.perf_counter()
            mode={'VMR':'vmr_reconstruction','Flat Relief':'flat_relief','No gate':'relief_no_gate'}.get(arm)
            if mode:s=relief_select(a,yy,groups,b,CFG,mode)
            elif arm=='Marginal': s=np.argsort(-np.sum((a.T@(yy-yy.mean(0)))**2,axis=1),kind='stable')[:b]
            elif arm=='Ridge rank':
                w=np.linalg.solve(a.T@a+len(a)*0.1*np.eye(a.shape[1]),a.T@(yy-yy.mean(0)))
                s=np.argsort(-np.sum(w*w,axis=1),kind='stable')[:b]
            else:s=np.argsort(-sparse_rank(a,yy),kind='stable')[:b]
            assert len(s)==b and len(set(s))==b
            pred=mlknn(a[:,s],yy,t[:,s],CFG); assert np.isfinite(pred).all()
            row=dict(fold=f,method=arm,n_test=len(te),budget=b,**metrics(y[te],pred),seconds=time.perf_counter()-tic)
            rows.append(row); details.append(dict(fold=f,method=arm,features=s.tolist(),test_ids=te.tolist()))
            print(row,flush=True)
        with (ROOT/'results'/'corel_external_folds.csv').open('w') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        (ROOT/'results'/'corel_external_selections.json').write_text(json.dumps(details))
if __name__=='__main__':main(sys.argv[1])
