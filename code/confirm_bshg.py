"""Matched seed-0 ten-fold test of BSHG (Guo et al., EAAI 2026).
Run with path to pinned authors' BSHG.py. Only the three used function
definitions are executed; the repository's unused torch/utils imports are
not required. Function bodies and defaults are unchanged. Min--max fit on
training features for nonnegative factorization; same standardized ML-kNN.
"""
import ast,csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from numpy.linalg import inv
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from run_experiments import load_dataset,mlknn,metrics
ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'config/experiment.json').read_text())
def main(fn,dataset,path,repeats=1):
    repeats=int(repeats); assert repeats in (1,5)
    suffix="bshg" if repeats==1 else "bshg_repeat"
    src=Path(fn).read_bytes()
    tree=ast.parse(src)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['_safe_ratio','hyper_l','bshg']]
    assert len(nodes)==3
    assert hashlib.sha256(src).hexdigest()=="be425375d975b3f1ba5cf31d50edf24fef0dbf63ecdfff35f5b576269dca8fbc"
    ns=dict(np=np,inv=inv,cdist=cdist)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),fn,'exec'),ns)
    bshg=ns['bshg']
    x,y,labels=load_dataset(Path(path),CFG['datasets'][dataset]); b=int(np.ceil(x.shape[1]*CFG['budget_fraction']))
    rows=[];details=[]
    for seed in range(repeats):
      for f,(tr,te) in enumerate(KFold(10,shuffle=True,random_state=seed).split(x)):
        start=time.perf_counter()
        np.random.seed(0)
        w=bshg(MinMaxScaler().fit_transform(x[tr]),y[tr])
        assert np.isfinite(w).all() and len(w)==x.shape[1]
        s=np.argsort(-w,kind='stable')[:b]
        sc=StandardScaler().fit(x[tr])
        pred=mlknn(sc.transform(x[tr])[:,s],y[tr],sc.transform(x[te])[:,s],CFG)
        r=dict(dataset=dataset,seed=seed,fold=f,method='BSHG-default',budget=b,n_test=len(te),**metrics(y[te],pred),seconds=time.perf_counter()-start)
        rows.append(r); details.append(dict(seed=seed,fold=f,method='BSHG-default',features=s.tolist(),test_ids=te.tolist()))
        print(r,flush=True)
        with (ROOT/'results'/f'{dataset}_{suffix}_folds.csv').open('w') as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        (ROOT/'results'/f'{dataset}_{suffix}_selections.json').write_text(json.dumps(details))
    (ROOT/'results'/f'{dataset}_{suffix}_source.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(src).hexdigest(),source_commit='c20176956c846e4c731537a9c910cf837d825309',input_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),defaults='unchanged; training-only minmax; ML-kNN standardized',dataset=dataset,repeats=repeats),indent=2))
if __name__=='__main__':main(*sys.argv[1:])
