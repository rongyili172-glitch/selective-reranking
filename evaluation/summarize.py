"""Aggregate the paired predictions without rerunning a reader. Retain question-level denominators."""
import csv,sys,json,math,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits
root=Path(__file__).resolve().parents[2]
src=root/'06_Results/raw_predictions';tables=root/'06_Results/tables';metric=root/'06_Results/metrics'
plan=json.loads((root/'08_Logs/method_lock.json').read_text('utf8'))
main=plan['method']
def read(p):
 with p.open(encoding='utf8') as f:
  for s in f:yield json.loads(s)
def aggregate(split,partial=False):
 folder=src/split
 specs=pd.read_csv(metric/f'{split}_competition.csv',dtype={'id':str},keep_default_na=False).set_index('id')
 methods=[m for b in plan['blocks'].get(split,[]) for m in b] if not partial else plan['blocks'][split][0]
 if not methods:methods=sorted(f.stem for f in folder.glob('*.jsonl'))
 assert len(set(methods))==len(methods)
 blocks=[]
 for m in methods:
  rows=[]
  for r in read(folder/(m+'.jsonl')):
   assert r['method']==m
   ans=r['answer'];sels=r['selector_calls'];calls=sels+[ans]
   d=r['intermediate']
   metrics=r['metrics']
   rows.append(dict(id=r['id'],method=m,**metrics,
      one_hit=int(metrics['n_hits']==1),zero_hit=int(metrics['n_hits']==0),
      confidence=d.get('confidence',np.nan),calls=len(sels),input_t=sum(t['input'] for t in calls),
      output_t=sum(t['output'] for t in calls),tokens=sum(t['input']+t['output'] for t in calls),
      reader_t=ans['input']+ans['output'],selector_t=sum(t['input']+t['output'] for t in sels),
      cached_t=sum(t['cache'] for t in calls),trace_ms=sum(t['wall_ms'] for t in calls),
      answer_cap=int(ans['stop']=='length'),selector_cap=sum(int(t['stop']=='length') for t in sels),
      backfill=int(d.get('filled',0)>0),selected=' '.join(map(str,r['presented'])),answer_key=ans['key']))
  frame=pd.DataFrame(rows).set_index('id')
  assert frame.index.is_unique and set(frame.index)==set(specs.index),(m,len(rows),len(specs))
  frame=frame.loc[specs.index]
  assert np.array_equal(frame['n_gold'].values,specs['n_support'].values)
  blocks.append(frame)
 long=pd.concat(blocks).join(specs,how='left').reset_index()
 long.to_csv(metric/f'{split}_questions.csv',index=False)
 return long,methods
def load(split):
 return pd.read_csv(metric/f'{split}_questions.csv',dtype={'id':str,'answer_key':str},low_memory=False)
def rng(label):
 return np.random.default_rng(int(hashlib.sha256(('JIIS-stat-v1/'+label).encode()).hexdigest()[:16],16))
def ci(diff,label,reps=10000):
 # The empirical distribution of a paired difference can be sampled exactly through its distinct values.
 # For discrete and short-answer scores this avoids allocating a reps x n matrix.
 d=np.asarray(diff,dtype=float)
 assert len(d)>0 and np.isfinite(d).all()
 v,n=np.unique(d,return_counts=True)
 if len(v)>1000:
  rs=rng(label);out=[]
  for i in range(0,reps,200):
   out.extend(rs.choice(d,size=(min(200,reps-i),len(d)),replace=True).mean(axis=1))
  draws=np.asarray(out)
 else:draws=rng(label).multinomial(len(d),n/len(d),size=reps)@v/len(d)
 return np.quantile(draws,[.025,.975]).tolist()
def swap_p(d,label,reps=100000):
 # Independently swap the two answer scores on each question. Count tied test statistics as extreme.
 d=np.asarray(d);v,n=np.unique(np.abs(d[d!=0]),return_counts=True)
 if not len(v):return 1.
 rs=rng(label);obs=abs(d.sum());extreme=0
 for i in range(0,reps,2000):
  block=min(reps-i,2000)
  s=(2*rs.binomial(n,.5,size=(block,len(n)))-n)@v
  extreme+=int(np.count_nonzero(np.abs(s)>=obs-1e-10))
 return (1+extreme)/(1+reps)
def mcnemar(d):
 assert set(np.unique(d))<={-1.,0.,1.}
 w=int((d>0).sum());l=int((d<0).sum())
 return binomtest(w,w+l,.5,alternative='two-sided').pvalue if w+l else 1.
def holm(ps):
 ordered=sorted(range(len(ps)),key=ps.__getitem__)
 result=np.zeros(len(ps));acc=0
 for i,j in enumerate(ordered):
  acc=max(acc,ps[j]*(len(ps)-i));result[j]=min(acc,1.)
 return result.tolist()
def contrast(a,b,key,label,infer=False):
 assert a.index.equals(b.index)
 d=(a[key].astype(float)-b[key].astype(float)).to_numpy()
 lo,hi=ci(d,label)
 result=dict(n=len(d),metric=key,proposed_mean=a[key].mean(),baseline_mean=b[key].mean(),delta=d.mean(),
     lower=lo,upper=hi,wins=(d>0).sum(),losses=(d<0).sum(),ties=(d==0).sum(),
     positive_contribution=d[d>0].sum()/len(d),negative_contribution=d[d<0].sum()/len(d))
 if infer:
  p=mcnemar(d) if key=='complete' else swap_p(d,label)
  result.update(test='exact_McNemar' if key=='complete' else 'paired_sign_flips_100k',p_unadjusted=p)
 return result
def summary(split,long,methods):
 frames={m:long[long.method==m].set_index('id').sort_index() for m in methods}
 a=frames[main];b=frames['set']
 assert a.index.equals(b.index)
 assert ((a['calls']>0)==(a['confidence']<.8)).all()
 assert np.array_equal(a.answer_key,np.where(a.calls>0,b.answer_key,frames['full'].answer_key))
 bykind={'all':np.ones(len(a),dtype=bool)}
 for k in sorted(a.kind.unique()):bykind['type_'+k]=a.kind==k
 for k in sorted(a.n_gold.unique()):bykind['support_'+str(k)]=a.n_gold==k
 if split=='twowiki_all':
  prefix={r['id'] for r in read(root/'04_Data/twowiki.jsonl')}
  original=a.index.isin(prefix)
  assert original.sum()==len(prefix)==2000 and (~original).sum()==10576
  for part,mask in [('initial',original),('additional',~original)]:
   bykind[part]=mask
   bykind[part+'_two']=mask&(a.n_gold==2)
   bykind[part+'_longer']=mask&(a.n_gold>2)
 expath=metric/f'{split}_exposure.csv'
 if expath.exists():
  exposure=pd.read_csv(expath,dtype={'id':str}).set_index('id').loc[a.index]
  bykind.update({'unseen_support_texts':exposure.support_texts_in_fit_pool==0,
     'unseen_support_titles':exposure.support_names_in_fit==0,
     'unseen_pair':exposure.support_title_set_in_fit==0,
     'some_text_seen':exposure.support_texts_in_fit_pool>0})
 bykind.update({'support_gt2':a.n_gold>2,'visible':(a.n_gold==2)&(a.gold_visible.astype(str).str.split('.').str[0]=='1'),
    'implicit':(a.n_gold==2)&(a.gold_visible.astype(str).str.split('.').str[0]=='0'),
    'few_pairs':a.many==0,'many_pairs':a.many==1,'repeated':a.repeated==1,'distinct':a.repeated==0,
    'direct_route':a.calls==0,'llm_route':a.calls==1,'set_one':b.n_hits==1,'set_zero':b.n_hits==0,
    'set_both':b.n_hits==2,'set_one_two_support':(b.n_hits==1)&(a.n_gold==2),'nontrivial_pool':a.candidates>2,
    'both_uncapped':(a.answer_cap==0)&(b.answer_cap==0)})
 group_rows=[];pair_rows=[]
 outcomes=['complete','recall','precision','one_hit','zero_hit','n_hits','k','em','f1','calls','input_t','output_t','tokens',
    'reader_t','selector_t','cached_t','trace_ms','answer_cap','selector_cap','backfill']
 for group,keep in bykind.items():
  if not sum(keep):continue
  for m,df in frames.items():
   part=df.loc[keep]
   vals=part[outcomes].mean().to_dict()
   vals.update(n_complete=part.complete.sum(),n_em=part.em.sum(),n_one=part.one_hit.sum(),n_zero=part.zero_hit.sum(),
        total_tokens=part.tokens.sum(),total_calls=part.calls.sum(),n_capped=part.answer_cap.sum(),
        n_selector_cap=part.selector_cap.sum(),n_filled=part['backfill'].sum())
   group_rows.append(dict(split=split,group=group,method=m,n=len(part),**vals))
  for m,frame in frames.items():
   if m==main or (group!='all' and m not in ['set','full']):continue
   keys=['complete','recall','f1','em'] if group=='all' else ['f1','recall','complete']
   if m=='set' and group=='all':keys+=['tokens']
   for k in keys:
    infer=split=='hotpot' and group=='all' and m=='set' and k in ['f1','complete']
    pair_rows.append(dict(split=split,group=group,proposed=main,baseline=m,
        **contrast(a.loc[keep],frame.loc[keep],k,f'{split}/{group}/{m}/{k}',infer)))
 df=pd.DataFrame(group_rows)
 df.to_csv(tables/f'{split}_groups.csv',index=False)
 df=df[df.group=='all'];df.to_csv(tables/f'{split}_overall.csv',index=False)
 pairs=pd.DataFrame(pair_rows)
 if split=='hotpot':
  primary=pairs[pairs.p_unadjusted.notna()].copy();assert len(primary)==2
  pairs.loc[primary.index,'p_holm']=holm(primary.p_unadjusted.tolist())
  pairs.loc[primary.index].to_csv(tables/'primary.csv',index=False)
 pairs.to_csv(tables/f'{split}_paired.csv',index=False)
 print(split,len(a),len(frames),'methods')
 print(df[['method','complete','recall','em','f1','calls','tokens']].round(4).to_string(index=False))
 print(pairs.loc[(pairs.group=='all')&(pairs.baseline=='set'),['metric','delta','lower','upper','wins','losses']].round(5).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(limits=1):
  for split in sys.argv[1:]:
   if split=='--partial':continue
   summary(split,*aggregate(split,'--partial' in sys.argv))
