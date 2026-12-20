"""Look up an archived example and its exact raw request in read-only mode."""
import argparse,json,sqlite3,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
def lookup(path,ident):
 with path.open(encoding='utf8') as fp:
  for row in map(json.loads,fp):
   if row['id']==ident:return row
 raise KeyError(f'{ident} not in {path}')
def check(req,tag):
 key=hashlib.sha256(json.dumps(req,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 assert key==tag,(tag,key)
def present(split,ident,names,verbose=False):
 assert split in ['pilot','check','hotpot','musique','twowiki','twowiki_april','twowiki_all']
 q=lookup(root/'04_Data'/(split+'.jsonl'),ident)
 folder=root/'06_Results/raw_predictions'/split
 db=sqlite3.connect((folder/'calls.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
 out=dict(id=ident,split=split,question=q['question'],answers=q['answers'],support=q['support'],
          titles={i:t for i,(t,b) in enumerate(q['docs'])},runs={})
 if verbose:out['input']=q
 for name in names:
  assert name in {s.stem for s in folder.glob('*.jsonl')}
  pred=lookup(folder/(name+'.jsonl'),ident)
  check(q,pred['input_sha256'])
  entry={k:pred[k] for k in ['presented','pred','metrics']}
  entry['titles']=[q['docs'][i][0] for i in pred['presented']]
  entry['confidence']=pred['intermediate'].get('confidence')
  entry['selector_calls']=len(pred['selector_calls'])
  entry['requests']=[]
  if verbose:entry['record']=pred
  for call in pred['selector_calls']+[pred['answer']]:
   a,b,utc=db.execute('SELECT request,response,utc FROM calls WHERE id=?',(call['key'],)).fetchone()
   req=json.loads(a);rep=json.loads(b)
   check(req,call['key'])
   assert rep['choices'][0]['message']['content']==call['raw']
   v=dict(sha256=call['key'],utc=utc,input=call['input'],output=call['output'],raw=call['raw'])
   if verbose:v.update(request=req,response=rep)
   entry['requests'].append(v)
  out['runs'][name]=entry
 db.close()
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('split');p.add_argument('id');p.add_argument('methods',nargs='*',default=['set','full','switch_80'])
 p.add_argument('--raw',action='store_true',help='Include original documents, prompts, replies, scores and parsed results.')
 a=p.parse_args()
 print(json.dumps(present(a.split,a.id,a.methods,a.raw),ensure_ascii=False,indent=2))
