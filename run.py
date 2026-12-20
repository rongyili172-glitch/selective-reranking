"""Paired retrieval and generation. Launch from any directory. SQL cache is per split."""
import json,sys,os,random,time,argparse,hashlib
from pathlib import Path
from baselines.model import Reader,answer_prompt,rank_prompt,parse_order,dumps,sha
from baselines.retrieval import Pool
from evaluation.scoring import scores
from collections import defaultdict
from statistics import mean
ROOT=Path(__file__).resolve().parents[1]
def readjson(path):
 with path.open(encoding='utf8') as f:
  for line in f:yield json.loads(line)
def seen(path):
 if not path.exists():return {}
 # Recover a partially written last record, retaining it in a recovery file.
 items={}
 with path.open('rb+') as f:
  while True:
   at=f.tell();b=f.readline()
   if not b:break
   if not b.endswith(b'\n'):
    path.with_suffix('.incomplete').write_bytes(b);f.seek(at);f.truncate();break
   r=json.loads(b);assert r['id'] not in items;items[r['id']]=r
 return items
def select(name,k,q,pool,reader):
 trace={};calls=[]
 if name=='closed':selected=[]
 elif name=='gold':selected=q['support']
 elif name=='all':selected=pool.order
 elif name=='adaptive':
  # Adaptive-k (EMNLP 2025), Sect. 3.3, with TF-IDF cosine scores.
  order=pool.rank(pool.cosines)
  upto=min(len(order),max(2,int(.9*len(order))))
  gaps=[pool.cosines[order[i]]-pool.cosines[order[i+1]] for i in range(upto-1)]
  cut=gaps.index(max(gaps))+1 if gaps else 1
  selected=order[:cut+5]
  trace=dict(scores=pool.cosines,cut=cut,buffer=5)
 elif name.startswith('bm25_'):
  selected=pool.order[:int(name.split('_')[1])]
 elif name in ['bm25','tfidf','mmr','rrf']:
  selected,trace['scores']=pool.choose(name,k)
 elif name in ['set','list']:
  z=reader.ask(rank_prompt(pool,name,k),max(24,6*k+8));calls.append(z)
  selected,count=parse_order(z['raw'],pool.order,k)
  trace.update(valid_ids=count,filled=max(0,k-count))
 else:
  from proposed_method.select import propose
  selected,trace,calls=propose(pool,k,name,reader)
 return selected,trace,calls
def evaluate(name,k,q,pool,reader):
 t=time.perf_counter()
 selected,trace,calls=select(name,k,q,pool,reader)
 assert len(selected)==len(set(selected)) and set(selected)<=set(pool.order)
 # A common presentation order removes answer changes caused only by permutation.
 chosen=[i for i in pool.order if i in selected]
 retrieval_ms=(time.perf_counter()-t)*1000
 ans=reader.ask(answer_prompt(pool,chosen),32)
 pred=ans['raw'].strip()
 m=scores(q,chosen,pred)
 return dict(id=q['id'],input_sha256=sha(q),method=name,budget=k,bm_order=pool.order,bm_scores=pool.scores,
     intermediate=trace,selector_calls=calls,selected=selected,presented=chosen,select_wall_ms=retrieval_ms,
     answer=ans,gold=q['answers'],support=q['support'],pred=pred,metrics=m)
def main():
 if os.name=='nt':
  # Hold a temporary system execution request while this foreground experiment runs.
  # Windows releases it when this thread exits. The display may still sleep.
  import ctypes
  print('System execution request',bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)),flush=True)
 a=argparse.ArgumentParser()
 a.add_argument('split')
 a.add_argument('methods',nargs='+')
 a.add_argument('--budget',type=int,default=2)
 a.add_argument('--limit',type=int)
 a.add_argument('--tag',default='')
 args=a.parse_args()
 if args.split not in ['pilot','check','fit']:assert (ROOT/'08_Logs/method_lock.json').exists()
 folder=ROOT/'06_Results/raw_predictions'/args.split
 folder.mkdir(exist_ok=True,parents=True)
 reader=Reader(folder/'calls.sqlite')
 files={m:folder/(m+args.tag+'.jsonl') for m in args.methods}
 previous={m:{i:(v['input_sha256'],v['budget']) for i,v in seen(f).items()} for m,f in files.items()}
 path=ROOT/'04_Data'/(args.split+'.jsonl')
 print('Run',args,'saved', {m:len(v) for m,v in previous.items()},flush=True)
 start=time.monotonic()
 rng=random.Random(20261215)
 n=0
 for ix,q in enumerate(readjson(path)):
  if args.limit and ix>=args.limit:break
  k=args.budget
  assert k>0
  order=args.methods.copy();rng.shuffle(order)
  pool=None
  for m in order:
   if q['id'] in previous[m]:
    assert previous[m][q['id']]==(sha(q),k)
    continue
   if pool is None:pool=Pool(q['question'],q['docs'])
   r=evaluate(m,k,q,pool,reader)
   with files[m].open('a',encoding='utf8') as f:print(dumps(r),file=f)
  if pool is not None:
   n+=1
   if n%20==0 or n==1:
    print(time.strftime('%F %T') if os.name!='nt' else time.strftime('%Y-%m-%d %H:%M:%S'),ix+1,'fresh calls',reader.n,'seconds/new row',round((time.monotonic()-start)/n,3),flush=True)
 print('elapsed',round(time.monotonic()-start,2),'new calls',reader.n)
 for m,f in files.items():
  vals=[r['metrics'] for r in readjson(f)]
  print(m,len(vals),{key:round(mean(v[key] for v in vals),4) for key in ['em','f1','complete','recall','k']},flush=True)
if __name__=='__main__':main()
