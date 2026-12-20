"""Question-level join keys and structural diagnostic strata. Gold is for analysis only."""
import csv,itertools,collections,sys,json
from structure import root,phrase,title,related
def describe(row):
 docs=row['docs'];heads=[title(t) for t,p in docs];bodies=[phrase(p) for t,p in docs]
 named=[int(related(t,phrase(row['question']))) for t in heads]
 edge=[[int(i!=j and related(heads[j],bodies[i])) for j in range(len(heads))] for i in range(len(heads))]
 def signature(i,j):return named[i]+named[j],max(edge[i][j],edge[j][i])
 pairs=[signature(i,j) for i,j in itertools.combinations(range(len(docs)),2)]
 count=sum(int(a==2 or b) for a,b in pairs)
 g=row['support']
 duplicate=len(set(heads))<len(heads)
 d=dict(id=row['id'],kind=row['kind'],candidates=len(heads),n_support=len(g),competing=count,many=int(count>=4),
        named=sum(named),edges=sum(map(sum,edge)),repeated=int(duplicate))
 if len(g)==2:
  a,b=signature(*g)
  d.update(gold_names=a,gold_link=b,gold_visible=int(a==2 or b))
 else:d.update(gold_names=None,gold_link=None,gold_visible=None)
 return d
def main(split):
 with (root/f'04_Data/{split}.jsonl').open(encoding='utf8') as src:
  data=[describe(json.loads(row)) for row in src]
 path=root/f'06_Results/metrics/{split}_competition.csv'
 with path.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
 print(split,len(data),{k:dict(collections.Counter(r[k] for r in data)) for k in ['many','repeated','gold_visible','gold_names','gold_link']})
if __name__=='__main__':
 for split in sys.argv[1:]:main(split)
