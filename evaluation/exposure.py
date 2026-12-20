"""Check for re-used support sets and source passages. No corpus identities are features."""
from pathlib import Path
import sys,csv,json,hashlib,re,unicodedata
from collections import Counter
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'03_Code'))
from run import readjson
from baselines.retrieval import tokens
def norm(text):return ' '.join(tokens(text))
def key(doc):
 title,body=doc
 return hashlib.sha256((norm(title)+'\n'+norm(body)).encode()).hexdigest()
def inputs(s):return readjson(root/f'04_Data/{s}.jsonl')
def titles(q):return tuple(sorted(norm(q['docs'][i][0]) for i in q['support']))
def main():
 names=set();gold=set();alls=set();pairs=set();questions=set()
 for q in inputs('fit'):
  names.update(titles(q));pairs.add(titles(q))
  codes=[key(doc) for doc in q['docs']]
  alls.update(codes);gold.update(codes[i] for i in q['support']);questions.add(norm(q['question']))
 totals={}
 for s in ['pilot','check','hotpot','twowiki','twowiki_all','musique']:
  rows=[]
  for q in inputs(s):
   ns=titles(q);ks=[key(q['docs'][i]) for i in q['support']]
   rows.append(dict(id=q['id'],n_gold=len(ns),question_in_fit=int(norm(q['question']) in questions),
     support_names_in_fit=sum(t in names for t in ns),support_title_set_in_fit=int(ns in pairs),
     support_texts_in_fit_labels=sum(k in gold for k in ks),support_texts_in_fit_pool=sum(k in alls for k in ks)))
  with (root/f'06_Results/metrics/{s}_exposure.csv').open('w',encoding='utf8',newline='') as f:
   w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
  totals[s]={key:dict(Counter(r[key] for r in rows)) for key in rows[0] if key!='id'}
  print(s,len(rows),totals[s]['question_in_fit'],totals[s]['support_title_set_in_fit'],totals[s]['support_texts_in_fit_pool'],flush=True)
 (root/'08_Logs/exposure.json').write_text(json.dumps(totals,indent=2),'utf8')
if __name__=='__main__':main()
