"""Read-only integrity audit. Reconstruct requests from the shared inputs, recompute metrics and verify cached responses."""
from pathlib import Path
import sys,json,sqlite3,importlib.util,hashlib,math
from collections import defaultdict
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'03_Code'))
from run import readjson,Pool,answer_prompt,rank_prompt,sha,scores
from evaluation.official import reference
def audit(split,methods):
 qs={q['id']:q for q in readjson(root/f'04_Data/{split}.jsonl')}
 loc=root/'06_Results/raw_predictions'/split
 db=sqlite3.connect((loc/'calls.sqlite').as_uri()+'?mode=ro',uri=True)
 assert db.execute('pragma integrity_check').fetchone()[0]=='ok'
 gold=reference(split)
 checks={};calls=set();fingerprints=set()
 def verify_call(rec,prompt):
  key=rec['key']
  req,out,ms=db.execute('select request,response,ms from calls where id=?',(key,)).fetchone()
  request=json.loads(req);response=json.loads(out)
  assert sha(request)==key and request['messages'][0]['content']==prompt
  assert request['model']=='qwen3-4b' and request['temperature']==0 and not request['chat_template_kwargs']['enable_thinking']
  assert response['model']=='qwen3-4b' and rec['raw']==response['choices'][0]['message']['content']
  assert rec['input']==response['usage']['prompt_tokens'] and rec['output']==response['usage']['completion_tokens']
  assert rec['wall_ms']==ms and ms>0
  calls.add(key);fingerprints.add(response['system_fingerprint'])
 for file in sorted(loc.glob('*.jsonl')):
  if methods and file.stem not in methods:continue
  ids=set();n=0
  for r in readjson(file):
   i=r['id'];assert i not in ids;ids.add(i)
   q=qs[i];assert sha(q)==r['input_sha256'] and q['answers']==r['gold'] and q['support']==r['support']
   assert r['pred']==r['answer']['raw'].strip()
   pool=Pool(q['question'],q['docs'])
   assert r['bm_order']==pool.order and r['presented']==[j for j in pool.order if j in r['selected']]
   assert len(set(r['selected']))==len(r['selected'])==len(r['presented'])
   verify_call(r['answer'],answer_prompt(pool,r['presented']))
   should=r['method'] in ['set','list'] or r['intermediate'].get('routed',False)
   assert len(r['selector_calls'])==int(should)
   if should:
    verify_call(r['selector_calls'][0],rank_prompt(pool,'list' if r['method']=='list' else 'set',r['budget']))
   assert r['metrics']==scores(q,r['presented'],r['pred'])
   em,expected=gold(r['pred'],q['answers'])
   assert math.isclose(r['metrics']['f1'],expected,abs_tol=1e-10)
   assert r['metrics']['em']==em
   n+=int(r['answer']['stop']=='length')
  assert set(qs)==ids,(file,len(ids),len(qs))
  checks[file.stem]=dict(records=len(ids),answer_limit=n,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
  print(file.name,len(ids),n,flush=True)
 assert set(methods)<=set(checks)
 result=dict(verified=checks,split=split,fingerprints=sorted(fingerprints),unique_model_calls=len(calls),
     stored_calls=db.execute('select count(*) from calls').fetchone()[0])
 (root/f'08_Logs/audit_{split}.json').write_text(json.dumps(result,indent=2),'utf8')
 print('matched records, calls, official answer scores',len(calls),fingerprints)
if __name__=='__main__':audit(sys.argv[1],sys.argv[2:])
