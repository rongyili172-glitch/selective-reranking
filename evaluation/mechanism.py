"""Matched diagnostic contrasts, including one-hit repairs and regressions. Causal labels are not inferred."""
from summarize import root,src,tables,metric,load,read,main,ci
from structure import signature
from threadpoolctl import threadpool_limits
from collections import Counter
import numpy as np
import pandas as pd
import sys,json
case=root/'05_Experiments/case_study'
def mean(v):return float(np.mean(v)) if len(v) else None
def labels(split,data):
 queries=read(root/f'04_Data/{split}.jsonl')
 perq=[]
 for q in queries:
  i=q['id'];gold=q['support']
  if len(gold)!=2:continue
  v={m:tuple(int(x) for x in str(data[m].at[i,'selected']).split()) for m in ['set','full',main]}
  def visible(pair):
   named,link=signature(q,pair)
   return int(named==2 or link)
  a,b=signature(q,gold);x,y=signature(q,v['set']);c,d=signature(q,v[main])
  perq.append(dict(id=i,gold_visible=visible(gold),set_lost=int(a>x or b>y),new_lost=int(a>c or b>d),
    set_named=x,set_link=y,proposed_named=c,proposed_link=d,gold_named=a,gold_link=b))
 return pd.DataFrame(perq).set_index('id')
def run(split):
 long=load(split);data={m:q.set_index('id').sort_index() for m,q in long.groupby('method')}
 A=data[main];N=len(A);S=data['set'];F=data['full']
 two=A.n_gold==2
 trace=labels(split,data).reindex(A.index)
 trace.to_csv(metric/f'{split}_title_omissions.csv',index_label='id')
 output=[];groups=[]
 for base in ['bm25','list','set','full','plain','tree_pair','tree_point','point']:
  if base not in data:continue
  B=data[base]
  assert A.index.equals(B.index)
  for (x,y),idx in pd.DataFrame({'x':B.n_hits,'y':A.n_hits}).loc[two].groupby(['x','y']).groups.items():
   delta=A.loc[idx,'f1']-B.loc[idx,'f1']
   output.append(dict(split=split,baseline=base,prior=x,after=y,n=len(idx),share_two=len(idx)/sum(two),
     baseline_f1=B.loc[idx,'f1'].mean(),proposed_f1=A.loc[idx,'f1'].mean(),f1_gain=(delta>0).sum(),
     f1_loss=(delta<0).sum(),delta=delta.mean(),contribution_two=delta.sum()/sum(two),contribution_all=delta.sum()/N))
  if split=='hotpot':
   check=sum(r['contribution_all'] for r in output if r['baseline']==base)
   assert abs(check-(A.f1-B.f1).mean())<1e-10
  parts={'two':two,'one':two&(B.n_hits==1),'both':two&(B.n_hits==2),'zero':two&(B.n_hits==0),
        'one_to_both':two&(B.n_hits==1)&(A.n_hits==2),'both_to_one':two&(B.n_hits==2)&(A.n_hits==1),
        'one_unchanged':two&(B.n_hits==1)&(A.n_hits==1),
        'longer':~two,'unrouted':A.calls==0,'routed':A.calls==1,
        'changed':A.selected!=B.selected,'same':A.selected==B.selected}
  if base=='set':
   parts.update({'one_lost':two&(S.n_hits==1)&(trace.set_lost==1),
    'one_preserved':two&(S.n_hits==1)&(trace.set_lost==0),'both_visible':two&(trace.gold_visible==1),
    'no_explicit':two&(trace.gold_visible==0),'one_visible':two&(S.n_hits==1)&(trace.gold_visible==1),
    'one_implicit':two&(S.n_hits==1)&(trace.gold_visible==0),'weak_header':A.repeated==1})
  for group,ix in parts.items():
   b=B.loc[ix];a=A.loc[ix];delta=a.f1-b.f1
   if not len(b):continue
   rec=dict(split=split,baseline=base,group=group,n=len(b),prior_f1=b.f1.mean(),new_f1=a.f1.mean(),
     prior_complete=int(b.complete.sum()),new_complete=int(a.complete.sum()),new_one=int(a.one_hit.sum()),
     new_zero=int(a.zero_hit.sum()),f1_gains=int((delta>0).sum()),f1_losses=int((delta<0).sum()),
     mean_gain=delta.mean(),contribution=delta.sum()/N,prior_recall=b.recall.mean(),new_recall=a.recall.mean(),
     changed=int((a.selected!=b.selected).sum()))
   if 'gold' in data:rec['gold_f1']=data['gold'].loc[ix,'f1'].mean()
   groups.append(rec)
 pd.DataFrame(output).to_csv(tables/f'{split}_transitions.csv',index=False)
 pd.DataFrame(groups).to_csv(tables/f'{split}_repairs.csv',index=False)
 summaries=[]
 for u,v in [('set',main),('full',main),('set','gold'),('all','gold'),('set','all'),('bm25','bm25_4'),('bm25',main),('closed','set'),('tree_pair',main)]:
  if u not in data or v not in data:continue
  a,b=data[u],data[v]
  for k in ['f1','em','complete','recall']:
   d=b[k]-a[k]
   summaries.append(dict(split=split,initial=u,final=v,metric=k,n=N,improved=int((d>0).sum()),hurt=int((d<0).sum()),
       zero_to_full=int((d==1).sum()),full_to_zero=int((d==-1).sum()),positive=d[d>0].sum()/N,negative=d[d<0].sum()/N,
       initial_mean=a[k].mean(),final_mean=b[k].mean(),delta=d.mean()))
 pd.DataFrame(summaries).to_csv(tables/f'{split}_contrasts.csv',index=False)
 cases={'repaired_and_correct':two&(S.n_hits==1)&(A.n_hits==2)&(S.f1==0)&(A.f1==1),
     'repaired_no_answer_gain':two&(S.n_hits==1)&(A.n_hits==2)&(S.f1==0)&(A.f1==0),
     'repaired_answer_hurt':two&(S.n_hits==1)&(A.n_hits==2)&(S.f1>A.f1),
     'new_omission_lost_answer':two&(S.n_hits==2)&(A.n_hits==1)&(S.f1==1)&(A.f1==0),
     'delegation_repair':two&(F.n_hits==1)&(A.n_hits==2)&(F.f1==0)&(A.f1==1),
     'delegation_hurt':two&(F.n_hits==2)&(A.n_hits==1)&(F.f1>A.f1),
     'both_missing_one':two&(S.n_hits==1)&(A.n_hits==1),
     'correct_despite_missing':(A.complete==0)&(A.em==1),
     'wrong_with_both':two&(A.complete==1)&(A.f1==0)}
 if 'all' in data:
  cases.update({'full_pool_interference':(A.complete==1)&(A.f1==1)&(data['all'].f1==0),
    'full_pool_rescue':(A.complete==1)&(A.f1==0)&(data['all'].f1==1)})
 index={key:sorted(A.index[ix].tolist()) for key,ix in cases.items()}
 (case/f'{split}_index.json').write_text(json.dumps(index,indent=1),'utf8')
 wanted=set(i for kk in index.values() for i in kk[:20])
 pick=['set','full',main,'bm25','tree_pair','all','gold']
 raw={m:{r['id']:r for r in read(src/split/(m+'.jsonl')) if r['id'] in wanted} for m in pick if m in data}
 with (case/f'{split}_examples.jsonl').open('w',encoding='utf8') as f:
  for q in read(root/f'04_Data/{split}.jsonl'):
   i=q['id']
   if i not in wanted:continue
   show={m:{'passages':r[i]['presented'],'answer':r[i]['pred'],'f1':r[i]['metrics']['f1'],'hits':r[i]['metrics']['n_hits']} for m,r in raw.items()}
   print(json.dumps(dict(id=i,groups=[key for key,ix in index.items() if i in ix],kind=q['kind'],question=q['question'],
    gold=q['answers'],titles=[d[0] for d in q['docs']],support=q['support'],confidence=float(A.at[i,'confidence']),
    routed=bool(A.at[i,'calls']),predictions=show),ensure_ascii=False),file=f)
 print(split,{k:len(v) for k,v in index.items()})
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for s in sys.argv[1:]:run(s)
