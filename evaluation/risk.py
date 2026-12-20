from pathlib import Path
import sys,json,math,statistics,itertools
from diagnose import load,root
def detail(r):
 k=len(r['bm_order'])
 links=list(itertools.combinations(range(k),2))
 v=r['intermediate']['pair_scores'];a=max(v)
 z=sum(math.exp(x-a) for x in v)
 order=sorted(range(len(v)),key=lambda i:-v[i])
 probs=[math.exp(v[i]-a)/z for i in order]
 marg=[sum(w for w,h in zip(probs,order) if j in links[h]) for j in range(k)]
 return [(links[t],p) for t,p in zip(order,probs)],marg
def main(split):
 p=root/'06_Results/raw_predictions'/split
 full=load(p/'full.jsonl')
 llm=load(p/'set.jsonl')
 rows=[]
 for i,r in full.items():
  if i not in llm:continue
  q=llm[i]
  ranking,marg=detail(r)
  h=lambda pair:len(set(pair)&set(r['support']))
  rank=next((ix+1 for ix,(pair,w) in enumerate(ranking) if h(pair)==2),1000)
  anchor=max(range(len(marg)),key=lambda j:marg[j])
  rows.append((ranking[0][1],max(marg),rank,int(rank==1),int(anchor in r['support']),q['metrics']['complete'],r['metrics']['f1'],q['metrics']['f1'],i))
 print('n, fraction gold in top 1,2,3,5,10 pairs',len(rows),[sum(t[2]<=k for t in rows) for k in [1,2,3,5,10]])
 for threshold in [.4,.5,.6,.7,.8,.9,.95,.99,1.01]:
  low=[r for r in rows if r[0]<threshold]
  if not low:continue
  print('below',threshold,len(low),'anchor posterior, top1, anchor hit, llm, f1, llm F1',*[round(statistics.mean(t[j] for t in low),3) for j in [1,3,4,5,6,7]],'switch EM evid/F1',sum(t[5] if t[0]<threshold else t[3] for t in rows),round(statistics.mean(t[7] if t[0]<threshold else t[6] for t in rows),4))
 print('one-hit partial fixes',sum(t[3] and not t[5] for t in rows),'broken',sum(t[5] and not t[3] for t in rows))
if __name__=='__main__':main(sys.argv[1])
