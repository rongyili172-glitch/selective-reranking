"""Supplementary 2Wiki release sensitivity on the same 2,000 IDs. The primary split is unchanged."""
import sys,json,os,random,time,sqlite3,csv
from pathlib import Path
from prepare import base,data,save
from wiki_versions import read,prepared
sys.path.insert(0,str(base/'03_Code'))
from run import Reader,readjson,sha,Pool,seen,dumps,evaluate
raw=base/'06_Results/raw_predictions'
old='twowiki';new='twowiki_april'
methods=json.loads((base/'08_Logs/method_lock.json').read_text('utf8'))['blocks'][old][0]
def prepare():
 audit=json.loads((base/'08_Logs/twowiki_versions.json').read_text('utf8'))
 assert audit['common']==12576 and audit['april']['alias_sha256']==audit['december']['alias_sha256']
 assert all(audit['differences'][k]==0 for k in ['question','canonical_answer','answer_id','kind','support_titles'])
 src,meta=read('2wiki_april.zip')
 def stream():
  for q in readjson(data/(old+'.jsonl')):
   r=src[q['id']]
   assert q['question']==r['question'] and q['answers'][0]==r['answer']
   q['docs']=[list(d) for d in prepared(r)]
   q['support']=[j for j,(t,b) in enumerate(q['docs']) if t in q['gold_titles']]
   assert sorted(q['docs'][j][0] for j in q['support'])==q['gold_titles']
   yield q
 assert len(save(new,stream()))==2000
class ReaderWithIdenticalRequests(Reader):
 def __init__(self,path):
  super().__init__(path)
  self.old=sqlite3.connect((raw/old/'calls.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
  self.inherited=0
 def ask(self,prompt,cap):
  request=dict(model='qwen3-4b',messages=[{'role':'user','content':prompt}],temperature=0,top_k=1,
      seed=17,max_tokens=cap,chat_template_kwargs={'enable_thinking':False})
  key=sha(request)
  if not self.db.execute('select 1 from calls where id=?',(key,)).fetchone():
   record=self.old.execute('select * from calls where id=?',(key,)).fetchone()
   if record:
    assert json.loads(record[1])==request
    with self.db:self.db.execute('insert into calls values(?,?,?,?,?)',record)
    self.inherited+=1
  return super().ask(prompt,cap)
def run():
 if os.name=='nt':
  import ctypes
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 for m in methods:assert sum(1 for _ in readjson(raw/old/(m+'.jsonl')))==2000
 d=raw/new;d.mkdir(exist_ok=True)
 reader=ReaderWithIdenticalRequests(d/'calls.sqlite')
 done={m:{i:v['input_sha256'] for i,v in seen(d/(m+'.jsonl')).items()} for m in methods}
 rng=random.Random(20261215)
 for row,q in enumerate(readjson(data/(new+'.jsonl')),1):
  pool=Pool(q['question'],q['docs'])
  order=methods.copy();rng.shuffle(order)
  for m in order:
   if q['id'] in done[m]:
    assert done[m][q['id']]==sha(q)
    continue
   v=evaluate(m,2,q,pool,reader)
   with (d/(m+'.jsonl')).open('a',encoding='utf8') as f:print(dumps(v),file=f)
  if row%100==0 or row==1:print(time.strftime('%Y-%m-%d %H:%M:%S'),row,'fresh',reader.n,'inherited',reader.inherited,flush=True)
 reader.old.close();reader.db.close()
def compare():
 import numpy as np,pandas as pd
 sys.path.insert(0,str(base/'03_Code/evaluation'))
 from summarize import ci
 qs={s:{q['id']:q for q in readjson(data/(s+'.jsonl'))} for s in [old,new]}
 rows=[]
 for m in methods:
  rec={s:{q['id']:q for q in readjson(raw/s/(m+'.jsonl'))} for s in [old,new]}
  assert len(rec[old])==len(rec[new])==2000 and rec[old].keys()==rec[new].keys()
  def text(s,i):return [qs[s][i]['docs'][j] for j in rec[s][i]['presented']]
  changed=[i for i in rec[old] if text(old,i)!=text(new,i)]
  same=set(rec[old])-set(changed)
  assert all(rec[old][i]['answer']['key']==rec[new][i]['answer']['key'] and rec[old][i]['pred']==rec[new][i]['pred'] for i in same)
  for key in ['complete','recall','em','f1']:
   values={s:np.array([rec[s][i]['metrics'][key] for i in rec[old]],dtype=float) for s in [old,new]}
   delta=values[new]-values[old];lo,hi=ci(delta,'versions/'+m+'/'+key)
   rows.append(dict(method=m,outcome=key,n=len(delta),original=values[old].mean(),april=values[new].mean(),difference=delta.mean(),
     low=lo,high=hi,changed_answer_inputs=len(changed),better=(delta>0).sum(),worse=(delta<0).sum()))
 out=pd.DataFrame(rows)
 out.to_csv(base/'06_Results/tables/twowiki_versions.csv',index=False)
 print(out[out.method=='switch_80'].round(5).to_string(index=False))
 for s in [old,new]:
  db=sqlite3.connect((raw/s/'calls.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
  ks={i[0] for i in db.execute('select id from calls')};db.close()
  if s==old:old_keys=ks
  else:print('distinct revised calls',len(ks),'shared',len(ks&old_keys),'new',len(ks-old_keys))
if __name__=='__main__':
 for stage in sys.argv[1:]:{'prepare':prepare,'run':run,'compare':compare}[stage]()
