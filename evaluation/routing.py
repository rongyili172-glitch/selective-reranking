"""Replay fixed branches on the same questions. Matched-call policies and supplemental learned-benefit controls."""
import sys,math,hashlib,csv,json,itertools
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from summarize import root,src,tables,metric,load,read,main,ci
from controls import route_tie
output=root/'05_Experiments/sensitivity'
features=['bm_max','bm_sd','bm_gap1','bm_gap2','confidence','score_gap','entropy','mass3','p_max_doc',
          'p_weak_doc','title_score','union','unique','link','anchored','ambiguous']
def descriptors(r):
 b=np.sort(r['bm_scores'])[::-1];gap=(b[1]-b[2])/max(b[0],1e-9) if len(b)>2 else 1.
 trace=r['intermediate'];x=np.array(trace['pair_scores'])
 p=np.exp(x-x.max());p/=p.sum()
 ix=np.argsort(-x,kind='stable')
 margin=x[ix[0]]-x[ix[1]] if len(x)>1 else 99.
 entropy=-np.dot(p,np.log(np.maximum(p,1e-300)))/math.log(max(2,len(p)))
 pairlist=list(itertools.combinations(range(len(b)),2))
 marginal=np.zeros(len(b))
 for (i,j),v in zip(pairlist,p):marginal[i]+=v;marginal[j]+=v
 weak=min(marginal[i] for i in r['selected']);w=trace['winning_features']
 assert abs(max(p)-trace['confidence'])<1e-12
 return [b[0],np.std(b),b[0]-b[1],gap,max(p),margin,entropy,p[ix[:3]].sum(),max(marginal),weak,
     w[6],w[8],w[9],w[14],w[17],w[21]]
def descriptions(split):
 a={r['id']:descriptors(r) for r in read(src/split/'full.jsonl')}
 return pd.DataFrame.from_dict(a,orient='index',columns=features)
def sides(split):
 df=load(split)
 return {m:v.set_index('id').sort_index() for m,v in df.groupby('method')}
def learned(train):
 # Additional labels are realized score changes on development questions. They are never needed by the proposed selector.
 xs=[];ys=[];zs=[]
 for s in train:
  t=sides(s);g=t['set'];u=t['full']
  xs.append(descriptions(s).loc[g.index,features].to_numpy())
  ys.extend((g.complete-u.complete).to_numpy());zs.extend((g.f1-u.f1).to_numpy())
 x=np.vstack(xs);mu=x.mean(axis=0);sd=x.std(axis=0);sd[sd<1e-10]=1
 X=(x-mu)/sd
 Y=np.column_stack([ys,zs]);base=Y.mean(axis=0)
 beta=np.linalg.solve(X.T@X+10*np.eye(X.shape[1]),X.T@(Y-base))
 model=dict(train=train,n=len(X),means=mu.tolist(),sd=sd.tolist(),features=features,lambda_l2=10.,
            coefficients=beta.tolist(),intercepts=base.tolist(),targets=['complete_gain','f1_gain'])
 (output/('benefit_fit_'+'_'.join(train)+'.json')).write_text(json.dumps(model,indent=2),'utf8')
 def predict(z):return ((z.loc[:,features].to_numpy()-mu)/sd)@beta+base
 return predict
def run(split):
 data=sides(split);S=data['set'];U=data['full'];P=data[main]
 n=len(P);k=int(P.calls.sum());conf=P.confidence.to_numpy()
 desc=descriptions(split).loc[P.index]
 train=['pilot','check'] if split not in ['pilot','check'] else ['pilot' if split=='check' else 'check']
 conditional=learned(train)(desc)
 tie=[route_tie(i) for i in P.index]
 assert np.array_equal(P.calls.to_numpy(),(conf<.80).astype(int))
 rows=[];masks=pd.DataFrame(index=P.index)
 keys=['complete','recall','f1','em','tokens']
 def record(label,low,cheap='full'):
  choose=np.zeros(n,dtype=bool);order=np.lexsort((tie,np.asarray(low,float)))
  choose[order[:k]]=True
  if label=='pair_confidence':assert np.array_equal(choose,P.calls.astype(bool).to_numpy())
  masks[label]=choose.astype('int8')
  values=np.where(choose[:,None],S[keys].to_numpy(),data[cheap][keys].to_numpy())
  row=dict(policy=label,backbone=cheap,n=n,n_routed=int(choose.sum()),overlap=int(sum(choose&P.calls.to_numpy().astype(bool))))
  for j,key in enumerate(keys):
   row[key]=values[:,j].mean()
   if key in ['complete','f1']:
    d=P[key].to_numpy()-values[:,j]
    lo,hi=ci(d,f'{split}/quota/{label}/{key}')
    row.update({key+'_delta':d.mean(),key+'_lo':lo,key+'_hi':hi})
  rows.append(row)
 record('pair_confidence',conf)
 record('pair_margin',desc.score_gap)
 record('pair_entropy',-desc.entropy)
 record('weak_doc',desc.p_weak_doc)
 record('bm25_margin',desc.bm_gap2)
 record('learned_coverage_gain',-conditional[:,0])
 record('learned_answer_gain',-conditional[:,1])
 for alt in ['plain','point','tree_pair','tree_plain']:
  if alt in data:
   record(alt+'_confidence',data[alt].confidence,alt)
   record(alt+'_same_queries',conf,alt)
 # Uniform routing at a fixed number of calls has this exact expectation.
 row=dict(policy='uniform_expectation',backbone='full',n=n,n_routed=k,overlap=k*k/n)
 for key in keys:
  row[key]=U[key].mean()*(1-k/n)+S[key].mean()*(k/n)
  if key in ['complete','f1']:
   d=P[key].to_numpy()-((1-k/n)*U[key].to_numpy()+(k/n)*S[key].to_numpy())
   lo,hi=ci(d,f'{split}/quota/uniform/{key}')
   row.update({key+'_delta':d.mean(),key+'_lo':lo,key+'_hi':hi})
 rows.append(row)
 masks.to_csv(output/f'{split}_matched_masks.csv',index_label='id')
 result=pd.DataFrame(rows).set_index('policy')
 control=output/f'{split}_controls.csv'
 if control.exists():
  alt=pd.read_csv(control).set_index('rule')
  np.testing.assert_allclose(result.loc[alt.index,keys].values,alt[keys].values,atol=1e-10,rtol=0)
 result.to_csv(tables/f'{split}_matched.csv')
 print(split,k,n,train,flush=True)
 for r in rows:print(r['policy'],r['n_routed'],round(r['complete'],4),round(r['f1'],4),round(r['tokens'],2))
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for s in sys.argv[1:]:run(s)
