"""Describe structural signatures of baseline omissions. Gold is used for diagnosis only."""
import json,re,sys,collections,itertools,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from baselines.retrieval import tokens
from diagnose import load,root
def phrase(s):return ' '+' '.join(tokens(s))+' '
def title(s):return phrase(re.sub(r'\s*\([^()]*\)\s*$','',s))
def related(t,s):return bool(t.strip()) and t in s
def signature(q,selected):
 a,b=selected;docs=q['docs']
 u,v=title(docs[a][0]),title(docs[b][0])
 h=phrase(q['question'])
 hits=int(related(u,h))+int(related(v,h))
 link=related(u,phrase(docs[b][1])) or related(v,phrase(docs[a][1]))
 return (hits,int(link))
if __name__=='__main__':
 split=sys.argv[1]
 qs=load(root/f'04_Data/{split}.jsonl')
 raw=root/'06_Results/raw_predictions'/split
 pred={m:load(raw/(m+'.jsonl')) for m in sys.argv[2:]}
 ids=set.intersection(*(set(x) for x in pred.values()))
 stat={}
 for m in pred:
  by=collections.defaultdict(list)
  for i in sorted(ids):
   r=pred[m][i];q=qs[i];s=r['selected'];g=q['support']
   if len(g)!=2 or len(s)!=2:continue
   h,l=signature(q,g);h2,l2=signature(q,s)
   nh=r['metrics']['n_hits']
   d=dict(q_title=h,linked=l,both_named=int(h==2),named_or_linked=int(h==2 or l),one_plus_link=int(h>=1 and l),sel_linked=l2,sel_titles=h2,
       sel_named_or_linked=int(h2==2 or l2),lost_link=int(l>l2),lost_title=int(h>h2),
       matches_lost=int(l>l2 or h>h2),support_missed=int(nh<2),f1=r['metrics']['f1'])
   if nh==1:
    a=next(iter(set(g)-set(s)));b=next(iter(set(g)&set(s)))
    missed=title(q['docs'][a][0])
    d.update(omitted_in_q=int(related(missed,phrase(q['question']))),omitted_in_kept=int(related(missed,phrase(q['docs'][b][1]))))
   for key in ['all',q['kind'],'hits'+str(nh),q['kind']+str(nh)]:
    by[key].append(d)
  stat[m]={k:dict(n=len(v),**{a:sum(j[a] for j in v if a in j) for a in v[0] if a!='f1'},f1=statistics.mean(j['f1'] for j in v)) for k,v in by.items()}
  for k in ['all','hits1','hits2']:
   if k in stat[m]:print(m,k,stat[m][k])
 if len(ids)==len(qs):
  (root/f'06_Results/metrics/{split}_structure.json').write_text(json.dumps(stat,indent=2),'utf8')
