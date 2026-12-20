from functools import lru_cache
from pathlib import Path
import numpy as np
import json,math
from .features import features,matrix,NAMES
from baselines.model import rank_prompt,parse_order

@lru_cache(None)
def load_weights(strength):
 f=Path(__file__).resolve().parents[1]/'configs'/f'logit_l2_{strength}.json'
 obj=json.loads(f.read_text('utf8'))
 assert obj['features']==NAMES
 return {m:np.asarray(v['weights']) for m,v in obj['models'].items()}
def representation(pool):
 if not hasattr(pool,'representation'):
  pairs,single,joint=features(pool)
  pool.singles=single
  pool.representation=(pairs,matrix(pairs,single,joint))
 return pool.representation
@lru_cache(None)
def tree(name):
 import lightgbm as lgb
 return lgb.Booster(model_file=str(Path(__file__).resolve().parents[1]/'configs'/(name+'.txt')))
def ranked(pool,pairs,scores):
 return sorted(range(len(scores)),key=lambda z:(-scores[z],sorted(pool.tie[i] for i in pairs[z])))
def propose(pool,k,name,reader):
 if k!=2:raise ValueError('Two-slot evidence comparison')
 pairs,x=representation(pool)
 parts=name.split('_')
 if parts[0] in {'switch','vote','anchor'}:
  mode=parts[0]
  threshold=int(parts[1])/100
  backbone=parts[3] if len(parts)>3 else 'full'
  initial,trace,_=propose(pool,k,backbone,reader)
  trace['routed']=trace['confidence']<threshold
  if not trace['routed']:return initial,trace,[]
  z=reader.ask(rank_prompt(pool,'set',k),max(24,6*k+8))
  hint,count=parse_order(z['raw'],pool.order,k)
  trace.update(hint=hint,valid_ids=count,filled=max(0,k-count))
  if mode=='switch':return hint,trace,[z]
  values=np.asarray(trace['pair_scores'])
  if mode=='vote':
   beta=math.log(float(parts[2]))
   reranked=values+np.array([beta*len(set(t)&set(hint)) for t in pairs])
  else:
   probs=np.exp(values-values.max());probs/=probs.sum()
   marginal=np.zeros(pool.n)
   for (i,j),v in zip(pairs,probs):marginal[i]+=v;marginal[j]+=v
   frozen=set(i for i,v in enumerate(marginal) if v>=float(parts[2])/100)
   trace.update(anchors=sorted(frozen),marginal=marginal.tolist())
   reranked=values+np.array([1e4*len(set(t)&frozen)+100*len(set(t)&set(hint)) for t in pairs])
  best=ranked(pool,pairs,reranked)[0]
  trace.update(updated_index=best)
  return list(pairs[best]),trace,[z]
 if name=='tree_point':
  p=tree(name).predict(pool.singles,num_threads=1)
  return pool.rank(p)[:k],dict(scores=p.tolist()),[]
 if name in ['tree_plain','tree_pair']:
  values=tree(name).predict(x if name=='tree_pair' else x[:,:16],num_threads=1)
 elif name=='link_bonus':
  values=x[:,0]+x[:,14]
 elif name=='cover_link':
  values=x[:,8]+x[:,14]
 elif name=='title_link':
  values=x[:,0]+x[:,6]+x[:,14]
 elif name=='walk':
  # Personalized PageRank on the title-mention graph, undirected and unweighted.
  n=pool.n
  mat=np.zeros((n,n))
  for (i,j),z in zip(pairs,x[:,14]):
   mat[i,j]=mat[j,i]=z
  a=np.array(pool.scores)
  a=a/a.sum() if a.sum()>0 else np.ones(n)/n
  deg=mat.sum(axis=1)
  mat[deg==0]=a;mat[deg>0]/=deg[deg>0,None]
  p=a.copy()
  for _ in range(120):
   nxt=.15*a+.85*(p@mat)
   if np.abs(nxt-p).sum()<1e-9:break
   p=nxt
  return pool.rank(nxt)[:k],dict(stationary=nxt.tolist()),[]
 else:
  config=name.split('@')
  weights=load_weights(config[1] if len(config)>1 else '1')[config[0]]
  values=x@weights
 ix=ranked(pool,pairs,values)
 best=ix[0]
 prob=np.exp(values-values[best]);prob/=prob.sum()
 trace=dict(pair_scores=values.tolist(),pair_order='lexicographic_zero_based',best_index=best,
    confidence=float(prob[best]),runner_up_index=ix[1] if len(ix)>1 else None,
    winning_features=x[best].tolist())
 return list(pairs[best]),trace,[]
