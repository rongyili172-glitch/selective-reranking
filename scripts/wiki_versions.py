"""Inspect the public December and April releases without replacing any evaluation input."""
from prepare import base,data,digest,norm
from pathlib import Path
from collections import Counter
import csv,json,zipfile,hashlib
def member(z,key):
 m=[s for s in z.namelist() if s.split('/')[-1]==key and not s.startswith('__MACOSX')]
 assert len(m)<=1,m
 return m[0] if m else None
def read(path):
 with zipfile.ZipFile(data/'source'/path) as z:
  md=member(z,'dev.json')
  assert md, z.namelist()[:15]
  with z.open(md) as f:dev={r['_id']:r for r in json.load(f)}
  ma=member(z,'id_aliases.json')
  meta=dict(file=path,member=md,n=len(dev),alias_file=ma,
            alias_sha256=hashlib.sha256(z.read(ma)).hexdigest() if ma else None)
  print(meta)
  return dev,meta
def prepared(q):
 return [(t,' '.join(s.strip() for s in ss if s.strip())) for t,ss in q['context']]
def delta(a,b):
 x=prepared(a);y=prepared(b)
 gold=lambda q:sorted({t for t,j in q['supporting_facts']})
 return dict(question=a['question']!=b['question'],canonical_answer=a['answer']!=b['answer'],answer_id=a['answer_id']!=b['answer_id'],
     kind=a['type']!=b['type'],support_titles=gold(a)!=gold(b),sentence_labels=a['supporting_facts']!=b['supporting_facts'],
     titles=[v[0] for v in x]!=[v[0] for v in y],original_lists=a['context']!=b['context'],
     joined=x!=y,joined_multiset=sorted(x)!=sorted(y),
     normalized_multiset=sorted((t,norm(s)) for t,s in x)!=sorted((t,norm(s)) for t,s in y))
if __name__=='__main__':
 a,ma=read('2wiki.zip');b,mb=read('2wiki_april.zip')
 sample=set(sorted(a,key=digest)[:2000])
 common=sorted(set(a)&set(b))
 entries=[]
 for i in common:entries.append(dict(id=i,sample=int(i in sample),**{k:int(v) for k,v in delta(a[i],b[i]).items()}))
 path=base/'08_Logs/twowiki_versions.csv'
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,list(entries[0]));w.writeheader();w.writerows(entries)
 def summary(rows):return {k:sum(t[k] for t in rows) for k in entries[0] if k not in ['sample','id']}
 rec=dict(december=ma,april=mb,common=len(common),differences=summary(entries),paired_sample_differences=summary([r for r in entries if r['sample']]))
 print(rec);path.with_suffix('.json').write_text(json.dumps(rec,indent=2),'utf8')
