"""Hide only headers in retrieval. Nested, deterministic, label-independent masks. No extra generation."""
from pathlib import Path
import numpy as np
import json,csv,sys,time,hashlib
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'03_Code'))
from run import readjson,select,dumps,Pool
from proposed_method.select import representation,load_weights,ranked
def mask(t,b):
 h=hashlib.sha256(('title-mask-v1\n'+t+'\n'+b).encode()).digest()
 return int.from_bytes(h[:8],'big')/2**64
def reverse_check(q,chosen,confidence):
 p=Pool(q['question'],q['docs'][::-1])
 x,d,_=select('full',2,q,p,None)
 names=sorted(q['docs'][j] for j in chosen)
 assert names==sorted(p.docs[j] for j in x)
 assert abs(d['confidence']-confidence)<1e-10
def run(name):
 path=root/f'05_Experiments/ablation/{name}/comparison.jsonl'
 fpath=root/f'05_Experiments/sensitivity/{name}_hidden.jsonl'
 methods=['bm25','point','plain','full']
 rates=[0,.25,.50,.75,1.]
 rows={(f,m):[] for f in rates for m in methods}
 ref=readjson(path);i=0
 with fpath.open('w',encoding='utf8') as w:
  for q,initial in zip(readjson(root/f'04_Data/{name}.jsonl'),ref,strict=True):
   assert q['id']==initial['id']
   msk=[mask(*d) for d in q['docs']]
   ix=set(q['support']);n=len(ix)
   results={}
   for f in rates:
    absent=[j for j,v in enumerate(msk) if v<f]
    p=Pool(q['question'],[['' if j in absent else t,b] for j,(t,b) in enumerate(q['docs'])])
    entry={'hidden':absent,'choices':{}}
    for m in methods:
     chosen,trace,_=select(m,2,q,p,None)
     if f==0:
      assert chosen==initial['choices'][m]
      if m=='full':reverse_check(q,chosen,trace['confidence'])
     hit=len(ix&set(chosen));entry['choices'][m]=chosen
     rows[f,m].append([len(absent)/p.n,hit/n,int(n==hit),int(hit==1),int(n==2),
             int(trace['confidence']<.8) if m=='full' else -1])
     if m=='full':entry['confidence']=trace['confidence']
    results[str(f)]=entry
   print(dumps(dict(id=q['id'],support=q['support'],masks=results)),file=w)
   i+=1
   if i%1000==0:print(name,i,flush=True)
 with fpath.with_suffix('.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['hidden_probability','selector','n','mean_hidden_share','recall','complete','one_hit','two_support_complete','would_defer'])
  for (rate,m),vals in rows.items():
   arr=np.array(vals)
   w.writerow([rate,m,len(vals),*arr[:,:4].mean(axis=0),arr[arr[:,4]==1,2].mean(),arr[:,5].mean() if m=='full' else ''])
 print(name,len(vals),'all original choices and reversed-order contents verified',flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:run(s)
