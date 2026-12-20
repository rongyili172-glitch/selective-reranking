"""Question and title evidence for an unordered pair. No labels or candidate position features."""
from collections import Counter
import re,math,itertools
import numpy as np
from baselines.retrieval import terms,tokens,Pool
def title_base(name):
 short=re.sub(r'\s*\([^()]*\)\s*$','',name).strip()
 return tokens(short) or tokens(name)
def phrase(ts):return ' '+' '.join(ts)+' '
def bigrams(ts):return set(zip(ts,ts[1:]))
def matched(name,haystack):
 return int(bool(name) and phrase(name) in haystack)
def coverage(w,vs):
 return sum(w.get(t,0.) for t in sorted(vs))
def features(pool):
 n=pool.n
 q=tokens(pool.question);text=phrase(q)
 qt=set(pool.query) or set(q)
 names=[title_base(t) for t,b in pool.docs]
 complete=[tokens(t) for t,b in pool.docs]
 bodies=[tokens(b) for t,b in pool.docs]
 body_text=list(map(phrase,bodies))
 mentions=[matched(t,text) for t in names]
 tfull=[matched(t,text) for t in complete]
 title_set=[set(terms(' '.join(t))) or set(t) for t in names]
 title_query=[ts & qt for ts in title_set]
 title_fraction=[len(v)/max(1,len(t)) for t,v in zip(title_set,title_query)]
 ambiguity=Counter(map(tuple,names))
 edge=[[int(i!=j and matched(names[j],body_text[i])) for j in range(n)] for i in range(n)]
 indeg=[sum(row[j] for row in edge) for j in range(n)]
 outdeg=list(map(sum,edge))
 # Inverse within-pool document frequency. Normalize before measuring unique contributions.
 w={t:math.log((n+1)/(1+pool.df[t]))+1 for t in sorted(qt)}
 denom=sum(w.values()) or 1.
 w={t:x/denom for t,x in w.items()}
 hits=[qt & set(s) for s in pool.words]
 qb=bigrams(q)
 bg=[qb & (bigrams(t)|bigrams(b)) for t,b in zip(complete,bodies)]
 bden=max(len(qb),1)
 peak=max(pool.scores) or 1.
 single=np.array([[pool.scores[i]/peak,pool.cosines[i],coverage(w,hits[i]),len(bg[i])/bden,
     coverage(w,title_query[i]),title_fraction[i],mentions[i],tfull[i]] for i in range(n)],dtype=np.float64)
 pairs=list(itertools.combinations(range(n),2))
 def discounted(i,j):
  if not edge[i][j]:return 0.
  return 1/math.sqrt(indeg[j]*outdeg[i]*ambiguity[tuple(names[j])])
 def pair(i,j):
  uq=hits[i]|hits[j];u=title_query[i]|title_query[j]
  h1=title_query[i]-title_query[j];h2=title_query[j]-title_query[i]
  c1=hits[i]-hits[j];c2=hits[j]-hits[i]
  m=mentions[i]*mentions[j]
  lij,lji=edge[i][j],edge[j][i]
  s,t=discounted(i,j),discounted(j,i)
  # Direction i -> j gives j an alternative source of evidence besides the question.
  source_i=mentions[i]/math.sqrt(ambiguity[tuple(names[i])])
  source_j=mentions[j]/math.sqrt(ambiguity[tuple(names[j])])
  return [
   coverage(w,uq),min(coverage(w,c1),coverage(w,c2)),len(bg[i]|bg[j])/bden,
   coverage(w,u),min(coverage(w,h1),coverage(w,h2)),int(m and h1 and bool(h2)) if h1 else 0,
   max(lij,lji),min(lij,lji),
   max(s,t),max(s*source_i,t*source_j),max(s*single[i,0],t*single[j,0]),
   source_i*source_j*int(bool(h1 and h2)),max(s*coverage(w,c2),t*coverage(w,c1)),
   int(names[i]==names[j])]
 joint=np.array([pair(i,j) for i,j in pairs],dtype=np.float64)
 return pairs,single,joint
POINT=['bm25','cosine','term_coverage','bigram_coverage','title_coverage','title_fraction','title_mention','full_title']
PAIR=['union','min_unique','union_bigram','title_union','min_title_unique','distinct_names',
      'link','reciprocal','discounted_link','anchored_link','relevant_source','unambiguous_names','new_target_terms','duplicate_title']
def matrix(pairs,single,joint):
 ix=np.array(pairs)
 return np.column_stack((single[ix[:,0]]+single[ix[:,1]],joint))
NAMES=POINT+PAIR
GROUPS={
 'point':list(range(8)),
 'joint':list(range(14)),
 'edge':list(range(8))+[14,15],
 'plain':list(range(16)),
 'full':list(range(22)),
 'no_cover':list(range(8))+[14,15,16,17,18,19,21],
 'no_title':list(range(4))+[8,9,10],
 'only_pair':[8,9,10,11,12,13,14,15,16,17,18,19,20,21],
}
