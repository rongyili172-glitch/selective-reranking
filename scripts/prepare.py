"""Fixed training partitions. Sequester the public evaluation sets until method lock."""
from pathlib import Path
from collections import Counter
import hashlib,json,sys,unicodedata,re
import pyarrow.parquet as pq
base=Path(__file__).resolve().parents[2]
data=base/'04_Data'
def digest(x):
 return hashlib.sha256(('JIIS/20261215/'+x).encode()).hexdigest()
def norm(s):
 return re.sub(r'\W+',' ',unicodedata.normalize('NFKC',s).casefold()).strip()
def hotpot(d):
 p=d['context']
 docs=[[t,' '.join(s.strip() for s in ss if s.strip())] for t,ss in zip(p['title'],p['sentences'])]
 gold=set(d['supporting_facts']['title'])
 return dict(id=d['id'],question=d['question'],answers=[d['answer']],kind=d['type'],docs=docs,
             support=[i for i,(t,_) in enumerate(docs) if t in gold],gold_titles=sorted(gold))
def rows(f):
 for batch in pq.ParquetFile(data/'source'/f).iter_batches(batch_size=256):
  yield from batch.to_pylist()
def save(name,rs):
 path=data/(name+'.jsonl')
 ids=set();cnt=Counter();dist=Counter()
 tmp=path.with_suffix('.tmp')
 with tmp.open('w',encoding='utf8') as w:
  for row in rs:
   assert row['id'] not in ids and row['docs'] and row['answers']
   ids.add(row['id']);cnt[row['kind']]+=1;dist[(len(row['docs']),len(row['support']))]+=1
   print(json.dumps(row,ensure_ascii=False),file=w)
 print(name,len(ids),cnt,dist)
 if path.exists() and path.read_bytes()!=tmp.read_bytes():raise RuntimeError('Existing split differs')
 tmp.replace(path)
 return ids
def split():
 files=['hp_train0.parquet','hp_train1.parquet']
 idx=[]
 for file in files:
  t=pq.read_table(data/'source'/file,columns=['level','id','question','type'])
  idx.extend((digest(d['id']),d['id'],norm(d['question'])) for d in t.to_pylist() if d['level']=='hard')
 unique={};seen=set()
 for h,i,q in sorted(idx):
  if q not in seen:unique[i]=len(unique);seen.add(q)
 print('train-hard',len(idx),'unique questions',len(unique))
 # Split before reading predictions. Retain all available records in the fitting partition.
 data_by_id={d['id']:hotpot(d) for f in files for d in rows(f) if d['id'] in unique}
 assert len(data_by_id)==len(unique)
 keys=list(unique)
 for name,keys_part in [('pilot',keys[:200]),('check',keys[200:500]),('fit',keys[500:])]:
  save(name,(data_by_id[i] for i in keys_part))
if __name__=='__main__':
 if sys.argv[1]=='train':split()
 elif sys.argv[1]=='hotpot':
  assert (base/'08_Logs/method_lock.json').exists()
  ids=save('hotpot',(hotpot(d) for d in rows('hp_dev.parquet')))
  assert len(ids)==7405
 else:raise ValueError(sys.argv[1])
