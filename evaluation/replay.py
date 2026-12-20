"""Offline, question-by-question reconstruction of every selection, prompt, response and reference metric."""
from pathlib import Path
import sys,sqlite3,json,math,hashlib,time
from collections import defaultdict,Counter
from datetime import datetime,timezone
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'03_Code'))
from run import readjson,evaluate,Pool,sha
from evaluation.official import reference
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
class Replay:
 def __init__(self,path):
  self.db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
  self.db.execute('pragma query_only=on')
  assert self.db.execute('pragma integrity_check').fetchone()[0]=='ok'
  self.store=set();self.count=Counter();self.fps=set();self.model_time=0.;self.tokens=0;self.utc=[]
 def begin(self,r):
  self.calls=list(reversed(r['selector_calls']+[r['answer']]))
 def ask(self,prompt,cap):
  request=dict(model='qwen3-4b',messages=[{'role':'user','content':prompt}],temperature=0,top_k=1,
     seed=17,max_tokens=cap,chat_template_kwargs={'enable_thinking':False})
  key=sha(request)
  old=self.calls.pop()
  assert old['key']==key,('request mismatch',old['key'],key)
  if key not in self.local:
   record=self.db.execute('select request,response,ms,utc from calls where id=?',(key,)).fetchone()
   req,output,ms,utc=record
   assert request==json.loads(req) and ms>0
   out=json.loads(output)
   assert out['model']=='qwen3-4b' and not out['choices'][0]['message'].get('reasoning_content')
   self.fps.add(out['system_fingerprint'])
   u=out['usage'];z=out['choices'][0]
   expected=dict(key=key,raw=z['message']['content'],stop=z['finish_reason'],input=u['prompt_tokens'],output=u['completion_tokens'],
     wall_ms=ms,cache=u.get('prompt_tokens_details',{}).get('cached_tokens',0))
   self.local[key]=expected
   if key not in self.store:
    self.store.add(key);self.utc.append(utc);self.model_time+=ms;self.tokens+=u['total_tokens']
   assert u['total_tokens']==expected['input']+expected['output']
  self.count[key]+=1
  v={**self.local[key],'reused':old['reused']}
  assert v==old
  return v
def replay(split,partial=False):
 folder=root/'06_Results/raw_predictions'/split
 files={f.stem:f for f in sorted(folder.glob('*.jsonl'))}
 plan=json.loads((root/'08_Logs/method_lock.json').read_text('utf8'))
 protocol='twowiki' if split in ('twowiki_april','twowiki_all') else split
 if protocol in plan['blocks']:
  groups=plan['blocks'][protocol]
  names=[m for b in (groups[:1] if partial else groups) for m in b]
  assert set(names)<=set(files)
  if not partial:assert set(files)==set(names),(names,set(files))
  files={m:files[m] for m in names}
 assert files
 ref=reference(split);reader=Replay(folder/'calls.sqlite')
 path=root/f'04_Data/{split}.jsonl'
 ablation=root/f'05_Experiments/ablation/{split}/comparison.jsonl'
 checks={m:Counter() for m in files}
 ids=set()
 for q,sel,*records in zip(readjson(path),readjson(ablation),*(readjson(p) for p in files.values()),strict=True):
  i=q['id'];assert i not in ids;ids.add(i)
  assert i==sel['id'] and sel['support']==q['support'] and sel['input_sha256']==sha(q)
  reader.local={};pool=Pool(q['question'],q['docs'])
  for (m,p),r in zip(files.items(),records,strict=True):
   assert r['id']==i and r['method']==m and r['budget']==2
   if m in sel['choices']:assert sel['choices'][m]==r['selected']
   reader.begin(r)
   reconstructed=evaluate(m,2,q,pool,reader)
   assert not reader.calls
   assert r['select_wall_ms']>=0
   for k,v in reconstructed.items():
    if k!='select_wall_ms':assert r[k]==v,(split,i,m,k)
   em,f1=ref(r['pred'],r['gold'])
   assert r['metrics']['em']==em and math.isclose(r['metrics']['f1'],f1,abs_tol=1e-10)
   checks[m].update(records=1,answer_limit=int(r['answer']['stop']=='length'),
                    selector_calls=len(r['selector_calls']),selector_limit=sum(int(z['stop']=='length') for z in r['selector_calls']),
                    parser_backfills=int(bool(r['intermediate'].get('filled'))))
  if len(ids)%1000==0:print(split,len(ids),len(reader.store),flush=True)
 nstored=reader.db.execute('select count(*) from calls').fetchone()[0]
 if not partial:assert nstored==len(reader.store),(nstored,len(reader.store))
 assert reader.fps=={'b13304-2dbf557c4'},reader.fps
 result=dict(split=split,verified_utc=datetime.now(timezone.utc).isoformat(),input_sha256=digest(path),
     questions=len(ids),methods=len(files),verified_records=sum(x['records'] for x in checks.values()),
     conditions={m:dict(**c,sha256=digest(files[m])) for m,c in checks.items()},unique_requests=len(reader.store),stored=nstored,
     logical_requests=sum(reader.count.values()),unique_prompt_plus_output_tokens=reader.tokens,unique_http_ms=reader.model_time,
     first=min(reader.utc),last=max(reader.utc),server_fingerprints=sorted(reader.fps),official_answers='pass',sqlite='ok',
     procedure='Full replay. Fresh feature computation and decoding of logged raw completions. Prompt hashes, support IDs, rankings and all metrics matched.')
 reader.db.close()
 suffix='_block0' if partial else ''
 j=root/f'08_Logs/replay_{split}{suffix}.json'
 j.write_text(json.dumps(result,indent=2),'utf8')
 print(split,len(files),len(ids),result['verified_records'],len(reader.store),'verified',flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:
  if s!='--partial':replay(s,'--partial' in sys.argv)
