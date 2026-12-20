"""QA answer metrics with dataset-specific rules and separate paragraph coverage."""
import re,string
from collections import Counter
def normalize(s):
 s=s.lower().translate(str.maketrans('','',string.punctuation))
 return ' '.join(re.sub(r'\b(a|an|the)\b',' ',s).split())
def f1(x,y,musique=False):
 if musique:
  if not x or not y:return float(x==y)
 elif x!=y and ({x,y}&{'yes','no','noanswer'}):return 0.
 a,b=x.split(),y.split()
 n=sum((Counter(a)&Counter(b)).values())
 return (2*n/(len(a)+len(b))) if n else 0.
def scores(row,chosen,pred):
 gold=list(map(normalize,row['answers']))
 v=normalize(pred)
 s=set(row['support'])
 hits=len(s.intersection(chosen))
 return dict(em=int(v in gold),f1=max(f1(v,g,row.get('corpus')=='musique') for g in gold),
  complete=int(hits==len(s) and bool(s)),recall=hits/max(1,len(s)),precision=hits/max(1,len(chosen)),
  n_hits=hits,n_gold=len(s),k=len(chosen))
