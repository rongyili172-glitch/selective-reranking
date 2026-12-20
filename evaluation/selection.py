"""Evaluate selectors without reading answer text. A variable subset of methods has generation outputs."""
from pathlib import Path
import sys,json,time,csv,statistics
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'03_Code'))
from run import Pool,select,readjson,dumps,sha
def evaluate(split,methods,suffix=''):
 src=root/f'04_Data/{split}.jsonl'
 raw=root/f'06_Results/raw_predictions/{split}'
 raw.mkdir(exist_ok=True,parents=True)
 # Store the pure selector comparisons outside the end-to-end prediction directory.
 loc=root/f'05_Experiments/ablation/{split}';loc.mkdir(exist_ok=True,parents=True)
 metrics={m:[] for m in methods}
 path=loc/('comparison'+suffix+'.jsonl')
 with path.open('w',encoding='utf8') as f:
  for q in readjson(src):
   p=Pool(q['question'],q['docs'])
   gold=set(q['support'])
   choices={}
   for m in methods:
    r,_,calls=select(m,2,q,p,None)
    assert not calls
    choices[m]=r;hits=len(set(r)&gold)
    metrics[m].append((hits/max(1,len(gold)),int(hits==len(gold)),hits,int(hits==1)))
   print(dumps(dict(id=q['id'],choices=choices,support=q['support'],input_sha256=sha(q))),file=f)
 with (loc/('summary'+suffix+'.csv')).open('w',newline='',encoding='utf8') as f:
  w=csv.writer(f);w.writerow(['method','n','recall','complete','mean_hits','one_hit'])
  for method,vals in metrics.items():
   row=[method,len(vals),*map(statistics.mean,zip(*vals))]
   print(*[round(v,4) if type(v)==float else v for v in row]);w.writerow(row)
if __name__=='__main__':evaluate(sys.argv[1],sys.argv[2:])
