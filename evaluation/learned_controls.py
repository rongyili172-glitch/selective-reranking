"""Supplemental classifier gates, evaluated only on archived branches.

Implement the top-five local feature families in Table 3 of When to Rerank?
(10.5220/0014803000004018) with TF-IDF vectors. Replace improvement of the
answer's rank by improvement of full-pair coverage. The other two targets adapt
the gate labels in arXiv:2609.22880, Section 3.3. No dense model, topic model,
or preprint test-fold tuning is used. These are task-specific comparisons.
"""
from collections import Counter
import sys,json,itertools,math
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from summarize import load,main,root,read,ci,tables
from routing import descriptions,features
from controls import route_tie
sys.path.insert(0,str(root/'03_Code'))
from baselines.retrieval import Pool,dot,normalized
import xgboost as xgb
folder=root/'05_Experiments/sensitivity'
local_names=['max_cosine','gap12','overlap','dispersion','centroid','cosine_entropy']
def local(pool):
 best=pool.rank(pool.cosines)[:5]
 scores=np.array([pool.cosines[i] for i in best])
 query=pool.vector(Counter(pool.query))
 overlaps=[len(set(pool.query)&set(pool.words[i]))/max(len(set(pool.query)),1) for i in best]
 center=Counter()
 for i in best:center.update(pool.vectors[i])
 dispersion=np.mean([1-dot(pool.vectors[i],pool.vectors[j]) for i,j in itertools.combinations(best,2)])
 p=scores/scores.sum() if scores.sum()>0 else np.full(len(scores),1/len(scores))
 entropy=-np.dot(p,np.log(np.maximum(p,1e-300)))
 return [scores[0],scores[0]-scores[1],np.mean(overlaps),dispersion,dot(normalized(center),query),entropy]
def data(split):
 metric=load(split)
 groups={k:f.set_index('id').sort_index() for k,f in metric.groupby('method') if k in ['set','full',main]}
 frame=pd.DataFrame.from_dict({q['id']:local(Pool(q['question'],q['docs'])) for q in read(root/f'04_Data/{split}.jsonl')},
                               orient='index',columns=local_names).sort_index()
 frame=frame.join(descriptions(split))
 assert frame.index.equals(groups['full'].index) and np.isfinite(frame.values).all()
 frame.to_csv(folder/f'{split}_gate_features.csv',index_label='id')
 return frame,groups
def logistic(X,y,Z):
 mu=X.mean(0);sd=X.std(0);sd[sd<1e-10]=1
 X=(X-mu)/sd;Z=(Z-mu)/sd
 def obj(b):
  logits=X@b[:-1]+b[-1]
  error=expit(logits)-y
  return (np.logaddexp(0,logits)-logits*y).sum()+.5*b[:-1]@b[:-1],np.r_[X.T@error+b[:-1],error.sum()]
 fit=minimize(obj,np.zeros(X.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(ftol=1e-12,maxiter=500))
 assert fit.success,fit.message
 b=fit.x
 return expit(Z@b[:-1]+b[-1]),dict(standardize_mean=mu.tolist(),standardize_sd=sd.tolist(),
     coefficients=b[:-1].tolist(),intercept=float(b[-1]),lambda_l2=1.)
def run(split):
 # Training uses exactly the same 500 development labels on every public evaluation split.
 train=['pilot','check'] if split not in ['pilot','check'] else ['pilot' if split=='check' else 'check']
 fit=[data(s) for s in train]
 X=pd.concat([x for x,_ in fit])
 y=pd.concat([g['full'].complete for _,g in fit]);z=pd.concat([g['set'].complete for _,g in fit])
 assert y.index.equals(X.index) and z.index.equals(X.index)
 targets={'rerank_helps':(z>y).to_numpy().astype(float),'static_misses':(y==0).to_numpy().astype(float)}
 Z,g=data(split)
 assert not set(X.index)&set(Z.index)
 A=g[main];S=g['set'];U=g['full']
 n=len(Z);k=int(A.calls.sum())
 ties=np.array([route_tie(i) for i in Z.index])
 options=dict(objective='binary:logistic',max_depth=2,eta=.05,min_child_weight=1,subsample=1.,
              colsample_bytree=1.,tree_method='hist',seed=17,nthread=1,reg_lambda=1.)
 rows=[];pred=pd.DataFrame(index=Z.index)
 fit_meta=dict(train=train,n_train=len(X),labels={k:int(v.sum()) for k,v in targets.items()},classifiers={})
 for label,kind,names,target in [('local_boost','xgb',local_names,'rerank_helps'),
                               ('pair_boost','xgb',features,'rerank_helps'),
                               ('lr_gain','logistic',features,'rerank_helps'),
                               ('lr_failure','logistic',features,'static_misses')]:
  a=X[names].values;b=Z[names].values;t=targets[target]
  if kind=='xgb':
   model=xgb.train(options,xgb.DMatrix(a,label=t,nthread=1),num_boost_round=60)
   score=model.predict(xgb.DMatrix(b,nthread=1))
   metadata=dict(options=options,rounds=60,model=json.loads(model.save_raw('json')))
  else:score,metadata=logistic(a,t,b)
  fit_meta['classifiers'][label]=dict(target=target,features=names,fit=metadata)
  assert np.isfinite(score).all()
  choose=np.zeros(n,dtype=bool)
  choose[np.lexsort((ties,-score))[:k]]=True
  pred[label+'_score']=score;pred[label+'_route']=choose.astype(int)
  row=dict(split=split,policy=label,target=target,n_train=len(X),n_pos=int(t.sum()),n=n,calls=int(choose.sum()),
           overlap=int((choose&(A.calls.values>0)).sum()))
  for m in ['complete','recall','em','f1','tokens']:
   values=np.where(choose,S[m],U[m]);row[m]=values.mean()
   if m in ['f1','complete']:
    diff=A[m].to_numpy()-values
    lo,hi=ci(diff,'gate/'+split+'/'+label+'/'+m)
    row.update({m+'_delta':diff.mean(),m+'_lo':lo,m+'_hi':hi})
  rows.append(row)
 (folder/('gate_fit_'+'_'.join(train)+'.json')).write_text(json.dumps(fit_meta,sort_keys=True,indent=1),'utf8')
 pred.to_csv(folder/f'{split}_classifiers.csv',index_label='id')
 result=pd.DataFrame(rows)
 result.to_csv(tables/f'{split}_classifiers.csv',index=False)
 print(result[['split','policy','target','n_train','n_pos','calls','overlap','complete','recall','f1','tokens']].round(4).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for s in sys.argv[1:]:run(s)
