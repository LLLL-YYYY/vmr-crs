import csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
for ds,n,b,d in [('EMOTIONS',593,15,72),('YEAST',2417,21,103)]:
 rows=list(csv.DictReader((root/'results'/f'{ds}_confirm_folds.csv').open()))
 selections=json.loads((root/'results'/f'{ds}_confirm_selections.json').read_text())
 assert len(rows)==len(selections)==350
 for seed in range(5):
  t=[x for x in selections if x['seed']==seed and x['method']=='VMR']
  assert sorted(i for x in t for i in x['test_ids'])==list(range(n))
  for fold in range(10):
   t=[x for x in selections if x['seed']==seed and x['fold']==fold]
   assert len(t)==7 and all(x['test_ids']==t[0]['test_ids'] for x in t)
   for x in t:
    assert len(x['features'])==len(set(x['features']))==(d if x['method']=='All features' else b)
 print(ds, 'all matched fold IDs, test coverage and budgets checked')
a=json.loads((root/'results'/'published_comparison_audit.json').read_text())
assert sum(r['favorable_nominal'] for m in a.values() for r in m['rows'])==26
print('Historical count checked: 26/32')
