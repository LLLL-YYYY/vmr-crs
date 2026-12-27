"""Download and check the two external, publicly provided inputs."""
from pathlib import Path
from urllib.request import urlopen
import hashlib,sys
out=Path(sys.argv[1] if len(sys.argv)>1 else 'data');out.mkdir(parents=True,exist_ok=True)
FILES={
'corel5k_six_view.mat':('https://raw.githubusercontent.com/KevinTan10/TSIEN/main/data/corel5k/corel5k_six_view.mat','21db00c49606193a6ab5c37896761fa8630aa7e2d58a7d55eb4bcde009851eb9'),
'BSHG.py':('https://raw.githubusercontent.com/MLFSGC/BSHG-for-multi-label-feature-selection/c20176956c846e4c731537a9c910cf837d825309/BSHG.py','be425375d975b3f1ba5cf31d50edf24fef0dbf63ecdfff35f5b576269dca8fbc')}
for name,(url,digest) in FILES.items():
 p=out/name
 if p.exists():
  b=p.read_bytes()
 else:
  with urlopen(url,timeout=90) as r:b=r.read()
 if hashlib.sha256(b).hexdigest()!=digest:raise RuntimeError(f'Unexpected file version: {name}')
 p.write_bytes(b)
 print(name,digest)
