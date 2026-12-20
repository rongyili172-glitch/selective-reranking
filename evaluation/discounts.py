"""Supplementary refits. Separate degree and title-multiplicity factors from the added interactions."""
from pathlib import Path
import sys,math,json,time,itertools,csv,hashlib
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'03_Code'))
from train import fit,extract,digest
from proposed_method.features import title_base,tokens,matched,coverage,phrase,NAMES
from proposed_method.select import representation,ranked,load_weights
from run import Pool,readjson,dumps
variants={'interactions':(False,False),'degree_only':(True,False),'title_only':(False,True),'both':(True,True)}
out=root/'05_Experiments/ablation'
def tails(p,pairs,x):
 # Recompute the last six terms independently. All variants have 22 coefficients.
 n=p.n
 name=[title_base(t) for t,_ in p.docs];multiplicity=Counter(tuple(t) for t in name)
 counts=np.array([multiplicity[tuple(t)] for t in name])
 mentions=p.singles[:,6]
 bodies=[phrase(tokens(body)) for _,body in p.docs]
 graph=np.array([[int(i!=j and matched(name[j],bodies[i])) for j in range(n)] for i in range(n)])
 outdeg=graph.sum(axis=1);indeg=graph.sum(axis=0)
 a,b=np.array(pairs).T
 def directed(src,tgt,degree,alias):
  divisor=np.ones(len(src))
  if degree:divisor*=outdeg[src]*indeg[tgt]
  if alias:divisor*=counts[tgt]
  return graph[src,tgt]/np.sqrt(np.maximum(1.,divisor))
 result={}
 ua=np.maximum(0.,x[:,8]-p.singles[b,2])
 ub=np.maximum(0.,x[:,8]-p.singles[a,2])
 for key,(degree,alias) in variants.items():
  fwd=directed(a,b,degree,alias);rev=directed(b,a,degree,alias)
  anchor=mentions/np.sqrt(counts) if alias else mentions
  z=np.column_stack((np.maximum(fwd,rev),np.maximum(fwd*anchor[a],rev*anchor[b]),
      np.maximum(fwd*p.singles[a,0],rev*p.singles[b,0]),x[:,13]/np.sqrt(counts[a]*counts[b]) if alias else x[:,13],
      np.maximum(fwd*ub,rev*ua),x[:,21]))
  result[key]=z
 assert np.allclose(result['both'],x[:,16:],atol=1e-12,rtol=1e-12)
 result['both']=x[:,16:]
 return result
def training():
 x,g,y=extract('fit');mat={k:[] for k in variants if k!='both'}
 for ix,q in enumerate(readjson(root/'04_Data/fit.jsonl')):
  pool=Pool(q['question'],q['docs'])
  pairs,xx=representation(pool)
  assert np.array_equal(x[g[ix]:g[ix]+len(xx)],xx)
  zs=tails(pool,pairs,xx)
  for k in mat:mat[k].append(zs[k])
  if ix%3000==0:print('verified',ix,flush=True)
 models={}
 for k,values in mat.items():
  x[:,16:]=np.concatenate(values)
  result=fit(x,g,y,1.)
  models[k]=result.x.tolist()
  print('fit',k,result.nit,result.fun,flush=True)
 models['both']=load_weights('1')['full'].tolist()
 o=dict(variants=variants,names=NAMES,models=models,training=digest(root/'04_Data/fit.jsonl'),script=digest(Path(__file__)))
 (out/'discount_refits.json').write_text(json.dumps(o,indent=2),'utf8')
 return o
def test(split,o):
 path=out/split;path.mkdir(exist_ok=True,parents=True)
 wts={k:np.array(v) for k,v in o['models'].items()}
 metrics={k:[] for k in variants}
 with (path/'discounts.jsonl').open('w',encoding='utf8') as f:
  for q in readjson(root/f'04_Data/{split}.jsonl'):
   p=Pool(q['question'],q['docs'])
   pairs,x=representation(p);pred={}
   for k,z in tails(p,pairs,x).items():
    v=x[:,:16]@wts[k][:16]+z@wts[k][16:]
    if k=='both':v=x@wts[k]
    b=ranked(p,pairs,v)[0];d=pairs[b]
    h=len(set(d).intersection(q['support']));n=len(q['support'])
    pred[k]=dict(selected=d,confidence=float(1/np.exp(v-v[b]).sum()))
    metrics[k].append([h/n,int(h==n),int(h==1)])
   print(dumps(dict(id=q['id'],choices=pred,support=q['support'])),file=f)
 with (path/'discounts.csv').open('w',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['variant','n','recall','complete','one_hit'])
  for k,rows in metrics.items():
   record=[k,len(rows),*np.mean(rows,axis=0)]
   print(split,*record,flush=True);w.writerow(record)
if __name__=='__main__':
 with threadpool_limits(limits=1):
  path=out/'discount_refits.json'
  o=training() if not path.exists() or '--refit' in sys.argv else json.loads(path.read_text('utf8'))
  assert o['script']==digest(Path(__file__)) and o['training']==digest(root/'04_Data/fit.jsonl')
  for s in sys.argv[1:]:
   if s!='--refit':test(s,o)
