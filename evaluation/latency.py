"""Balanced, uncached deployment timings. Use an idle single-slot server, never concurrent with the main run."""
from pathlib import Path
import sys,os,random,hashlib,time,json,statistics
from datetime import datetime,timezone
import requests,numpy as np,pandas as pd
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'03_Code'))
from run import evaluate,seen,readjson,Pool,sha,dumps
from baselines.pacing import Pace
from proposed_method.select import tree,load_weights
from summarize import ci
from evaluation.official import reference
here=root/'05_Experiments/efficiency';here.mkdir(exist_ok=True)
methods=['bm25','set','full','switch_80','tree_pair','all']
def sample_order():
 return sorted(readjson(root/'04_Data/hotpot.jsonl'),key=lambda d:hashlib.sha256(('latency-17/'+d['id']).encode()).digest())
class Offline:
 def __init__(self,row):
  self.raw=list(reversed(row['captures']))
 def ask(self,prompt,cap):
  raw=self.raw.pop()
  request=dict(model='qwen3-4b',messages=[{'role':'user','content':prompt}],temperature=0,top_k=1,
     seed=17,max_tokens=cap,chat_template_kwargs={'enable_thinking':False},cache_prompt=False)
  assert raw['request']==request
  out=raw['response']
  assert out['system_fingerprint']=='b13304-2dbf557c4' and out['model']=='qwen3-4b'
  ans=out['choices'][0];usage=out['usage']
  assert not ans['message'].get('reasoning_content')
  a=usage.get('prompt_tokens_details',{}).get('cached_tokens')
  b=out.get('timings',{}).get('cache_n')
  assert (a==0 or a is None and b==0) and b in (None,0)
  assert usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens']
  return dict(key=sha(request),raw=ans['message']['content'],stop=ans['finish_reason'],input=usage['prompt_tokens'],
              output=usage['completion_tokens'],wall_ms=raw['wall_ms'],cache=0,reused=False)
class Uncached:
 def __init__(self):
  self.http=requests.Session();self.http.trust_env=False
  self.url=os.environ.get('QWEN_ENDPOINT','http://127.0.0.1:18084/v1/chat/completions')
  self.pace=Pace(here/'gpu.csv');self.begin()
 def begin(self):self.wait=0.;self.captures=[]
 def ask(self,prompt,cap):
  req=dict(model='qwen3-4b',messages=[{'role':'user','content':prompt}],temperature=0,top_k=1,
     seed=17,max_tokens=cap,chat_template_kwargs={'enable_thinking':False},cache_prompt=False)
  t=time.perf_counter();self.pace.before();self.wait+=time.perf_counter()-t
  then=datetime.now(timezone.utc).isoformat()
  t=time.perf_counter();r=self.http.post(self.url,json=req,timeout=(10,180))
  ms=(time.perf_counter()-t)*1000
  r.raise_for_status();obj=r.json()
  assert obj['model']=='qwen3-4b' and not obj['choices'][0]['message'].get('reasoning_content')
  u=obj['usage'];cache=u.get('prompt_tokens_details',{}).get('cached_tokens')
  other=obj.get('timings',{}).get('cache_n')
  assert cache==0 or (cache is None and other==0),(cache,other)
  assert other in (None,0)
  self.captures.append(dict(request=req,response=obj,wall_ms=ms,utc=then))
  ans=obj['choices'][0]
  t=time.perf_counter();self.pace.after(ms);self.wait+=time.perf_counter()-t
  return dict(key=sha(req),raw=ans['message']['content'],stop=ans['finish_reason'],input=u['prompt_tokens'],
              output=u['completion_tokens'],wall_ms=ms,cache=0,reused=False)
def run(n):
 assert n%6==0 and n<=180
 if os.name=='nt':
  import ctypes
  ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
 questions=sample_order()
 # One independent warm-up question is outside the timing set.
 reader=Uncached()
 load_weights('1');tree('tree_pair')
 w=questions[-1]
 evaluate('set',2,w,Pool(w['question'],w['docs']),reader)
 with (here/'warmup.jsonl').open('a',encoding='utf8') as f:print(dumps({'id':w['id'],'calls':reader.captures}),file=f)
 rng=random.Random(17)
 paths={m:here/(m+'.jsonl') for m in methods}
 done={m:set(seen(p)) for m,p in paths.items()}
 for ix,q in enumerate(questions[:n]):
  if ix%6==0:
   order=methods.copy();rng.shuffle(order)
  offset=ix%6
  for slot,m in enumerate(order[offset:]+order[:offset]):
   if q['id'] in done[m]:continue
   reader.begin()
   start=time.perf_counter();p=Pool(q['question'],q['docs'])
   sample=evaluate(m,2,q,p,reader)
   seconds=time.perf_counter()-start
   calls=sample['selector_calls']+[sample['answer']]
   model=sum(z['wall_ms'] for z in calls)
   active=(seconds-reader.wait)*1000
   assert active>=model>0 and len(calls)==len(reader.captures)
   # The generic selection timer includes pacing when a selector HTTP call is made.
   # Only active_ms below is used for the deployment comparison.
   sample.update(slot=slot,ix=ix,active_ms=active,model_ms=model,client_ms=active-model,
     wait_ms=reader.wait*1000,elapsed_ms=seconds*1000,captures=reader.captures)
   with paths[m].open('a',encoding='utf8') as f:print(dumps(sample),file=f)
  if ix%12==11 or ix==0:print(time.strftime('%Y-%m-%d %H:%M:%S'),ix+1,'complete',flush=True)
 summarize(n)
def summarize(n):
 stats=[];items=[]
 questions=sample_order()[:n];official=reference('hotpot')
 rng=random.Random(17);slots=[]
 for ix,q in enumerate(questions):
  if ix%6==0:
   order=methods.copy();rng.shuffle(order)
  slots.append(order[ix%6:]+order[:ix%6])
 for m in methods:
  data=list(readjson(here/(m+'.jsonl')))
  original={d['id']:(d['presented'],d['pred'],d['metrics']['f1']) for d in readjson(root/f'06_Results/raw_predictions/hotpot/{m}.jsonl')}
  for a in data:
   ix=a['ix'];q=questions[ix]
   assert q['id']==a['id'] and slots[ix][a['slot']]==m
   replay=Offline(a)
   result=evaluate(m,2,q,Pool(q['question'],q['docs']),replay)
   assert not replay.raw and all(v==a[k] for k,v in result.items() if k!='select_wall_ms')
   em,f1=official(a['pred'],q['answers'])
   assert em==a['metrics']['em'] and abs(f1-a['metrics']['f1'])<1e-10
   assert abs(a['model_ms']-sum(c['wall_ms'] for c in a['captures']))<1e-6
   assert abs(a['active_ms']+a['wait_ms']-a['elapsed_ms'])<1e-6 and a['client_ms']>=0
   assert abs(a['active_ms']-a['model_ms']-a['client_ms'])<1e-6
   old=original[a['id']]
   assert not any(c['request']['cache_prompt'] for c in a['captures'])
   assert all(c['request']['model']=='qwen3-4b' for c in a['captures'])
   assert len(a['captures'])==1+len(a['selector_calls'])
   assert a['answer']['raw']==a['captures'][-1]['response']['choices'][0]['message']['content']
   for z,call in zip(a['selector_calls']+[a['answer']],a['captures'],strict=True):
    assert z['key']==sha(call['request']) and z['wall_ms']==call['wall_ms']
    assert z['cache']==0 and not z['reused']
   items.append(dict(id=a['id'],method=m,slot=a['slot'],active_ms=a['active_ms'],model_ms=a['model_ms'],
      elapsed_ms=a['elapsed_ms'],model_requests=len(a['captures']),cached_tokens=sum(c['cache'] for c in a['selector_calls']+[a['answer']]),
      client_ms=a['client_ms'],wait_ms=a['wait_ms'],f1=a['metrics']['f1'],original_f1=old[2],
      presentation_match=int(a['presented']==old[0]),answer_match=int(a['pred']==old[1]),calls=len(a['selector_calls'])))
 df=pd.DataFrame(items)
 assert df.groupby('method')['id'].nunique().eq(n).all() and len(df)==len(methods)*n
 assert df.groupby(['method','slot']).size().eq(n/6).all()
 assert df.groupby('id').size().eq(len(methods)).all()
 df.to_csv(here/'times.csv',index=False)
 ours=df[df.method=='switch_80'].set_index('id').sort_index()
 branches=[]
 for m in methods:
  a=df[df.method==m].set_index('id').sort_index()
  t=a.active_ms.to_numpy();lo,hi=ci((ours.active_ms-a.active_ms).to_numpy(),'latency/'+m)
  elo,ehi=ci((ours.elapsed_ms-a.elapsed_ms).to_numpy(),'latency/with_pacing/'+m)
  for selected,subset in a.groupby('calls'):
   branches.append(dict(method=m,calls=int(selected),n=len(subset),mean_ms=subset.active_ms.mean(),
      median_ms=subset.active_ms.median(),p90_ms=subset.active_ms.quantile(.9),elapsed_ms=subset.elapsed_ms.mean(),
      n_requests=subset.model_requests.sum(),cached_tokens=subset.cached_tokens.sum(),
      changed_context=int((subset.presentation_match==0).sum()),changed_answer=int((subset.answer_match==0).sum()),
      changed_f1=int((subset.f1!=subset.original_f1).sum())))
  stats.append(dict(method=m,n=n,mean_ms=t.mean(),median_ms=np.median(t),p90_ms=np.quantile(t,.9),p95_ms=np.quantile(t,.95),
      delta_mean_ms=ours.active_ms.mean()-t.mean(),lo=lo,hi=hi,model_mean_ms=a.model_ms.mean(),client_mean_ms=a.client_ms.mean(),
      mean_wait_ms=a.wait_ms.mean(),defer=a.calls.mean(),presentation_match=a.presentation_match.mean(),answer_match=a.answer_match.mean(),
      f1=a.f1.mean(),original_f1=a.original_f1.mean(),p10_ms=np.quantile(t,.1),
      mean_elapsed_ms=a.elapsed_ms.mean(),delta_elapsed_ms=ours.elapsed_ms.mean()-a.elapsed_ms.mean(),
      elapsed_lo=elo,elapsed_hi=ehi,n_requests=a.model_requests.sum(),cached_tokens=a.cached_tokens.sum(),
      changed_f1=int((a.f1!=a.original_f1).sum())))
 branch=pd.DataFrame(branches)
 assert branch.n.sum()==6*n and branch.cached_tokens.sum()==0
 assert branch.n_requests.sum()==6*n+df.calls.sum()
 branch.to_csv(root/'06_Results/tables/latency_branches.csv',index=False)
 out=pd.DataFrame(stats);out.to_csv(root/'06_Results/tables/latencies.csv',index=False)
 print(out[['method','n','mean_ms','median_ms','p95_ms','delta_mean_ms','lo','hi','presentation_match','answer_match']].round(3).to_string(index=False))
if __name__=='__main__':
 (summarize if '--summarize' in sys.argv else run)(int(next((v for v in sys.argv[1:] if v.isdigit()),180)))
