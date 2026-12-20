"""Fit a regularized conditional logit over unordered evidence pairs, never on official evaluation data."""
from pathlib import Path
import time,json,hashlib,sys,os
import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from proposed_method.features import Pool,features,matrix,NAMES,GROUPS
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def extract(split):
 f=ROOT/f'04_Data/{split}.jsonl'
 files=[f,Path(__file__),Path(__file__).parent/'proposed_method/features.py',Path(__file__).parent/'baselines/retrieval.py']
 key=hashlib.sha256(''.join([digest(p) for p in files]).encode()).hexdigest()
 cache=ROOT/f'05_Experiments/pilot/{split}_{key[:12]}.npz'
 if cache.exists():
  d=np.load(cache);return d['x'],d['group'],d['pos']
 mats=[];lengths=[];g=[];start=time.perf_counter()
 with f.open(encoding='utf8') as src:
  for ix,line in enumerate(src):
   q=json.loads(line)
   pool=Pool(q['question'],q['docs'])
   pairs,single,joint=features(pool)
   mats.append(matrix(pairs,single,joint))
   lengths.append(len(pairs))
   g.append(pairs.index(tuple(sorted(q['support']))))
   if (ix+1)%2000==0:print('extracted',ix+1,round(time.perf_counter()-start,2),flush=True)
 x=np.vstack(mats);group=np.cumsum([0]+lengths[:-1]);pos=group+np.array(g)
 np.savez(cache,x=x,group=group,pos=pos)
 print(split,x.shape,'extraction s',time.perf_counter()-start)
 return x,group,pos
def fit(x,group,pos,reg):
 # Exact softmax. A query with only one pair has zero information.
 sizes=np.diff(np.r_[group,len(x)]);qix=np.repeat(np.arange(len(group)),sizes)
 observed=x[pos].sum(axis=0)
 def obj(b):
  s=x@b; peaks=np.maximum.reduceat(s,group)
  un=np.exp(s-peaks[qix]);den=np.add.reduceat(un,group)
  loss=np.sum(peaks+np.log(den)-s[pos])+.5*reg*(b@b)
  grad=(un/den[qix])@x-observed+reg*b
  return loss,grad
 r=minimize(obj,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options=dict(maxiter=350,ftol=1e-12,gtol=1e-6))
 if not r.success:raise ValueError(r.message)
 return r
def main():
 out=ROOT/'03_Code/configs'
 x,g,y=extract('fit');v,vg,vy=extract('pilot')
 regs=[1.] if len(sys.argv)==1 else [float(r) for r in sys.argv[1:]]
 for reg in regs:
  models={}
  for name,ix in GROUPS.items():
   start=time.perf_counter()
   result=fit(np.ascontiguousarray(x[:,ix]),g,y,reg)
   b=np.zeros(len(NAMES));b[ix]=result.x
   s=v@b
   print(reg,name,'pilot correct',sum(s[vy]==np.maximum.reduceat(s,vg)),len(vg),'time',round(time.perf_counter()-start,3),'iter',result.nit,flush=True)
   models[name]=dict(weights=b.tolist(),train_nll_penalized=float(result.fun),iterations=int(result.nit))
  obj=dict(training='fit',training_sha256=digest(ROOT/'04_Data/fit.jsonl'),n=len(g),lambda_l2=reg,features=NAMES,models=models)
  (out/f'logit_l2_{reg:g}.json').write_text(json.dumps(obj,indent=2),'utf8')
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
