"""Retrieve-only analysis. The denominator of complete coverage is explicit for every stratum."""
from summarize import root,metric,tables,read,ci
import sys,json,hashlib,csv
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
def groups(info):
 two=info.n_support==2
 g={'all':np.full(len(info),True),'two_support':two,'more_than_two':~two,
     'explicit':two&(info.gold_visible==1),'implicit':two&(info.gold_visible==0),
     'few_candidates':two&(info.many==0),'many_candidates':two&(info.many==1),
     'repeated_titles':two&(info.repeated==1),'unique_titles':two&(info.repeated==0),
     'single_link':two&(info.gold_link==1)&(info.gold_names<2),'two_named':two&(info.gold_names==2),
     'cross_mention':two&(info.gold_link==1),'no_cross_mention':two&(info.gold_link==0)}
 for k in info.kind.unique():g['type_'+k]=(info.kind==k)
 for k in info.n_support.unique():g['gold_'+str(k)]=info.n_support==k
 return {k:np.asarray(v) for k,v in g.items() if np.any(v)}
def selection(name):
 loc=root/f'05_Experiments/ablation/{name}'
 info=pd.read_csv(metric/f'{name}_competition.csv',dtype={'id':str})
 assert not info.id.duplicated().any()
 stats=[];changes=[]
 for base in ['comparison','discounts']:
  path=loc/(base+'.jsonl')
  if not path.exists():continue
  matrix=[]
  for i,r in enumerate(read(path)):
   if i==0:methods=list(r['choices'])
   g=set(r['support'])
   assert info.id.iat[i]==r['id'] and len(g)==info.n_support.iat[i]
   def hits(m):
    a=r['choices'][m]
    selected=a if base=='comparison' else a['selected']
    assert len(set(selected))==2
    return len(g.intersection(selected))
   matrix.append([hits(m) for m in methods])
  a=np.array(matrix);gold=info.n_support.to_numpy()[:,None]
  assert len(matrix)==len(info)
  complete=(a==gold).astype(float);recall=a/gold;one=(a==1).astype(float)
  if base=='comparison':
   original=a[:,methods.index('full')]
   expected=pd.read_csv(loc/'summary.csv').set_index('method').loc[methods]
   for col,actual in [('complete',complete),('recall',recall),('one_hit',one)]:assert np.allclose(expected[col].to_numpy(),actual.mean(axis=0),atol=1e-10,rtol=1e-10)
   pairs=[('full','bm25'),('full','point'),('full','joint'),('full','edge'),('full','plain'),('tree_pair','tree_point'),('tree_pair','tree_plain'),('full','tree_pair')]
  else:
   assert np.array_equal(original,a[:,methods.index('both')])
   pairs=[('both','interactions'),('both','degree_only'),('both','title_only'),('degree_only','interactions')]
  for group,keep in groups(info).items():
   for j,k in enumerate(methods):
    stats.append(dict(split=name,run=base,group=group,selector=k,n=keep.sum(),complete=complete[keep,j].mean(),
                 recall=recall[keep,j].mean(),one_hit=one[keep,j].mean(),n_complete=int(complete[keep,j].sum()),
                 n_one=int(one[keep,j].sum()),n_zero=(a[keep,j]==0).sum(),recall_ceiling=(2/gold[keep]).mean(),
                 coverage_ceiling=(gold[keep]<=2).mean()))
   if group.startswith('gold_') or group.startswith('type_'):continue
   for u,v in pairs:
    for key,x in [('complete',complete),('recall',recall)]:
     if group=='more_than_two' and key=='complete':continue
     if group not in ['all','two_support','more_than_two'] and key=='recall':continue
     d=x[keep,methods.index(u)]-x[keep,methods.index(v)]
     lo,hi=ci(d,f'{name}/{group}/static/{u}_{v}/{key}')
     changes.append(dict(split=name,run=base,group=group,first=u,second=v,metric=key,n=len(d),
                   difference=d.mean(),lo=lo,hi=hi,wins=(d>0).sum(),losses=(d<0).sum()))
 pd.DataFrame(stats).to_csv(tables/f'{name}_retrieval.csv',index=False)
 pd.DataFrame(changes).to_csv(tables/f'{name}_retrieval_deltas.csv',index=False)
 print(name,'verified selectors, questions',a.shape[0],flush=True)
def hide(names):
 rows=[];count=0
 for name in names:
  p=root/f'05_Experiments/sensitivity/{name}_hidden.jsonl'
  if not p.exists():continue
  values=[]
  for row in read(p):
   gold=set(row['support'])
   if len(gold)!=2:continue
   count+=1
   q=[]
   for rate,item in sorted(row['masks'].items(),key=lambda x:float(x[0])):
    q.append([float(rate),int(set(item['choices']['full'])==gold),int(item['confidence']<.8),int(set(item['choices']['bm25'])==gold)])
   values.append(q)
  v=np.array(values)
  for i,t in enumerate(v[0,:,0]):
   rec=dict(split=name,n=len(values),masked=t)
   for j,key in enumerate(['complete','calls','bm25'],1):
    b=v[:,i,j]
    p=b.mean();n=len(b);z=1.959963984540054
    m=(p+z*z/(2*n))/(1+z*z/n)
    h=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    lo,hi=ci(b-v[:,0,j],f'{name}/mask/{i}/{key}')
    rec.update({key:p,key+'_lo':m-h,key+'_hi':m+h,key+'_change':(b-v[:,0,j]).mean(),
                key+'_change_lo':lo,key+'_change_hi':hi})
   rows.append(rec)
 if rows:pd.DataFrame(rows).to_csv(tables/'title_mask.csv',index=False)
 print(count,'two-support questions in masking analysis')
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for name in sys.argv[1:]:selection(name)
  hide(['hotpot','twowiki','twowiki_all','musique'])
