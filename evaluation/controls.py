"""Counterfactual routing on logged predictions. No LLM scores or gold labels enter the gate."""
import csv,sys,hashlib
from pathlib import Path
from statistics import mean
from diagnose import root,load
def route_tie(i):
 return hashlib.sha256(('route-tie/'+str(i)).encode()).hexdigest()
def lexical_gap(d):
 s=sorted(d['bm_scores'],reverse=True)
 return (s[1]-s[2])/max(s[0],1e-9) if len(s)>2 else 1.
def compute(split):
 raw=root/'06_Results/raw_predictions'/split
 loc=root/'05_Experiments/sensitivity'
 cheap=load(raw/'full.jsonl');dense=load(raw/'set.jsonl');policy=load(raw/'switch_80.jsonl')
 ids=list(cheap)
 assert set(cheap)==set(dense)==set(policy)
 def conf(i):return cheap[i]['intermediate']['confidence']
 def margin(i):
  v=sorted(cheap[i]['intermediate']['pair_scores'],reverse=True)
  return v[0]-v[1] if len(v)>1 else 99.
 def vectors(data):
  return {k:[r['metrics'][k] for r in data] for k in ['em','f1','complete','recall']}
 expected=set(i for i in ids if conf(i)<.8)
 for i in ids:
  chosen=(dense if i in expected else cheap)[i]
  assert chosen['presented']==policy[i]['presented']
  assert chosen['answer']['key']==policy[i]['answer']['key']
  assert (i in expected)==bool(policy[i]['selector_calls'])
 def scores(label,chosen):
  selected=[(dense if i in chosen else cheap)[i] for i in ids]
  ms=vectors(selected);summ=dict(rule=label,n=len(ids),calls=len(chosen),fraction=len(chosen)/len(ids),**{k:mean(v) for k,v in ms.items()})
  for key in ['complete','f1']:
   diffs=[v-dense[i]['metrics'][key] for i,v in zip(ids,ms[key])]
   summ[key+'_wins']=sum(d>0 for d in diffs);summ[key+'_losses']=sum(d<0 for d in diffs)
  summ['tokens']=mean(sum(z['input']+z['output'] for z in [v['answer']]+v['selector_calls']) for v in selected)
  return summ
 def export(rows,name):
  with (loc/f'{split}_{name}.csv').open('w',newline='',encoding='utf8') as f:
   w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
 rows=[scores(str(t),set(i for i in ids if conf(i)<t)) for t in [0,.1,.2,.3,.4,.5,.6,.7,.75,.8,.85,.9,.95,.99,1.01]]
 rows[-1]['rule']='always'
 export(rows,'thresholds')
 alternatives=[scores('pair_confidence',expected)]
 for key,fn in [('pair_margin',margin),('bm25_margin',lambda i:lexical_gap(cheap[i]))]:
  alternatives.append(scores(key,set(sorted(ids,key=lambda i:(fn(i),route_tie(i)))[:len(expected)])))
 # Exact expectation over all uniformly drawn same-size subsets.
 p=len(expected)/len(ids)
 alternatives.append({k:('uniform_expectation' if k=='rule' else rows[0][k]*(1-p)+rows[-1][k]*p) for k in rows[0]})
 export(alternatives,'controls')
 print(split,[(r['rule'],r['calls'],round(r['complete'],4),round(r['f1'],4)) for r in alternatives])
 rows=[]
 for a,b in [(0,.2),(.2,.4),(.4,.6),(.6,.8),(.8,.9),(.9,1.01)]:
  ss=[i for i in ids if a<=conf(i)<b]
  if not ss:continue
  rec=dict(low=a,high=min(1,b),n=len(ss),mean_score=mean(conf(i) for i in ss))
  for nm,obj in [('pair',cheap),('set',dense)]:
   for k in ['f1','complete']:
    rec[nm+'_'+k]=mean(obj[i]['metrics'][k] for i in ss)
  rows.append(rec)
 export(rows,'reliability')
if __name__=='__main__':compute(sys.argv[1])
