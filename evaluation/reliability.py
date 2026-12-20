"""Does the concentration of the static distribution identify useful reranking calls?

Descriptive only. Scoring is restricted to feasible pairs for calibration.
Thresholds, branch outputs and the two primary tests are unaffected.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from summarize import root,load,main,tables,ci
from threadpoolctl import threadpool_limits
destination=root/'05_Experiments/sensitivity'

def diagnostics(prob,observed):
 p=np.asarray(prob,float);y=np.asarray(observed,float)
 assert p.shape==y.shape and p.ndim==1 and len(y) and np.isin(y,[0,1]).all()
 assert np.isfinite(p).all() and min(p)>=0 and max(p)<=1
 n=len(p);bins=np.minimum(9,(10*p).astype(int))
 # Ten fixed, equal-width bins. The right endpoint 1 is in the last bin.
 mass=np.bincount(bins,weights=y-p,minlength=10)
 ece=np.abs(mass).sum()/n
 pos=int(y.sum());neg=n-pos
 auc=((rankdata(p,method='average')@y)-pos*(pos+1)/2)/(pos*neg) if pos*neg else None
 return dict(mean_confidence=p.mean(),static_complete=y.mean(),bias=(p-y).mean(),
             brier=np.mean(np.square(p-y)),constant_brier=y.var(),ece10=ece,auc=auc)

def run(split):
 data={m:g.set_index('id').sort_index() for m,g in load(split).groupby('method')}
 u,s,a=[data[k] for k in ['full','set',main]]
 assert np.array_equal(u.confidence.values,a.confidence.values)
 assert s.index.equals(a.index) and s.index.equals(u.index)
 summary=[];bins=[];contrast=[]
 feasible=u.n_gold.to_numpy()==2
 conf=u.confidence.to_numpy()
 below=conf<.8
 assert np.array_equal(below,a.calls.to_numpy().astype(bool))
 for name,mask in [('all',np.ones(len(u),dtype=bool)),('two_support',feasible),
                   ('two_nontrivial',feasible&(u.candidates.to_numpy()>2)),('longer',~feasible)]:
  if not mask.any():continue
  if name in ['two_support','two_nontrivial']:
   summary.append(dict(split=split,stratum=name,n=mask.sum(),**diagnostics(conf[mask],u.complete.to_numpy()[mask])))
  cuts=np.minimum(9,(10*conf).astype(int))
  for k in range(10):
   ix=mask&(cuts==k)
   if not ix.any():continue
   row=dict(split=split,stratum=name,lower=k/10,upper=(k+1)/10,n=ix.sum(),mean_confidence=conf[ix].mean())
   for col in ['complete','recall','em','f1']:
    row['static_'+col]=u[col].to_numpy()[ix].mean()
    row['set_'+col]=s[col].to_numpy()[ix].mean()
   bins.append(row)
  for side,selector in [('deferred',below),('kept',~below)]:
   ix=mask&selector
   if not ix.any():continue
   for k in ['complete','recall','f1','em','tokens']:
    if k=='complete' and name=='longer':continue
    d=(s[k]-u[k]).to_numpy()[ix]
    lo,hi=ci(d,f'{split}/rerank_effect/{name}/{side}/{k}')
    contrast.append(dict(split=split,stratum=name,group=side,metric=k,n=len(d),total=mask.sum(),
       mean_confidence=conf[ix].mean(),static=u[k].to_numpy()[ix].mean(),always=s[k].to_numpy()[ix].mean(),
       always_minus_static=d.mean(),lo=lo,hi=hi,wins=(d>0).sum(),losses=(d<0).sum(),
       contribution=d.sum()/mask.sum()))
  for k in ['complete','recall','f1','em','tokens']:
   x=np.where(below,s[k].to_numpy(),u[k].to_numpy())
   np.testing.assert_allclose(a[k],x,atol=1e-12,rtol=0)
   if k=='complete' and name=='longer':continue
   for side,diff in [('deferred',a[k]-u[k]),('kept',s[k]-a[k])]:
    vals=[v['contribution'] for v in contrast if v['stratum']==name and v['metric']==k and v['group']==side]
    assert abs(sum(vals)-diff.to_numpy()[mask].mean())<1e-10
 stats=pd.DataFrame(summary)
 stats.to_csv(tables/f'{split}_calibration.csv',index=False)
 pd.DataFrame(bins).to_csv(destination/f'{split}_bins.csv',index=False)
 contrasts=pd.DataFrame(contrast)
 contrasts.to_csv(tables/f'{split}_branches.csv',index=False)
 print(stats.round(4).to_string(index=False))
 print(contrasts.query("stratum=='all' and metric in ['complete','f1']").round(4).to_string(index=False))

if __name__=='__main__':
 with threadpool_limits(limits=1):
  for name in sys.argv[1:]:run(name)
