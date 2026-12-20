"""Sensitivity to repeated evidence sets. Sample entire groups of questions with replacement.

Group IDs are hashes of sorted normalized support titles, for post-hoc analysis only.
The point estimand weights each question equally; group bootstrap draws have variable size.
"""
import hashlib,json,sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import load,read,rng,main,tables,metric,root
sys.path.insert(0,str(root/'03_Code'))
from baselines.retrieval import tokens
def key(q):
 names=sorted(' '.join(tokens(t)) for t in q['gold_titles'])
 return hashlib.sha256(json.dumps(names,ensure_ascii=False).encode()).hexdigest()
def cluster_ci(d,indices,label,reps=10000):
 d=np.asarray(d,dtype=float)
 _,ix=np.unique(indices,return_inverse=True)
 assert len(ix)==len(d) and len(d)>0
 sums=np.bincount(ix,weights=d);sizes=np.bincount(ix)
 nc=len(sizes)
 # Cluster pairs with equal sufficient statistics are exchangeable when resampling.
 values,n=np.unique(np.column_stack([sums,sizes]),axis=0,return_counts=True)
 rs=rng(label);draw=[]
 for i in range(0,reps,250):
  weights=rs.multinomial(nc,n/nc,size=min(reps-i,250))
  u=weights@values
  draw.extend(u[:,0]/u[:,1])
 return np.quantile(draw,[.025,.975])
def run(split):
 z=load(split)
 a=z[z.method==main].set_index('id').sort_index()
 g=pd.Series({q['id']:key(q) for q in read(root/'04_Data'/(split+'.jsonl'))}).loc[a.index]
 g.to_csv(metric/f'{split}_evidence_groups.csv',index_label='id',header=['group_sha256'])
 stats=[]
 two=a.n_gold==2
 for group,mask in [('all',a.n_gold>0),('two_support',two),('longer',~two)]:
  if not mask.any() or (group=='two_support' and two.all()):continue
  ids=g[mask];counts=Counter(ids)
  for m in ['set','full','tree_pair']:
   b=z[z.method==m].set_index('id').sort_index()
   if not len(b):continue
   assert a.index.equals(b.index)
   for k in ['complete','recall','f1']:
    if k=='complete' and group=='longer':continue
    d=(a[k]-b[k])[mask]
    lo,hi=cluster_ci(d,ids,f'{split}/cluster/{group}/{m}/{k}')
    stats.append(dict(split=split,group=group,baseline=m,metric=k,n=len(d),clusters=len(counts),
        repeated_questions=sum(v for v in counts.values() if v>1),max_size=max(counts.values()),
        delta=d.mean(),low=lo,high=hi,equal_cluster_delta=d.groupby(ids).mean().mean()))
 frame=pd.DataFrame(stats)
 frame.to_csv(tables/f'{split}_cluster.csv',index=False)
 print(frame.query("group=='all' and baseline=='set'").round(5).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for name in sys.argv[1:]:run(name)
