"""Paired decomposition and error examples. Does not use answer overlap as a substitute for provenance."""
import statistics,json,sys,collections
from pathlib import Path
root=Path(__file__).resolve().parents[2]
def load(f):return {d['id']:d for d in map(json.loads,f.read_text('utf8').splitlines())}
def analyze(split):
 qs=load(root/f'04_Data/{split}.jsonl')
 raw=root/'06_Results/raw_predictions'/split
 pred={f.stem:load(f) for f in sorted(raw.glob('*.jsonl'))}
 for m in pred:assert set(pred[m])==set(qs),(m,len(pred[m]),len(qs))
 ids=list(qs)
 def metric(m,i,name='f1'):return pred[m][i]['metrics'][name]
 def avg(m,idx,name='f1'):return statistics.mean(metric(m,i,name) for i in idx) if idx else None
 report=dict(n=len(ids),groups={},decomposition={},cases={})
 for group in ['all_questions']+sorted({r['kind'] for r in qs.values()}):
  ix=[i for i in ids if group=='all_questions' or qs[i]['kind']==group]
  block={'n':len(ix)}
  for m in pred:
   block[m]={s:avg(m,ix,s) for s in ['em','f1','recall','precision','complete','k']}
   block[m]['answer_truncated']=sum(pred[m][i]['answer']['stop']=='length' for i in ix)
   block[m]['fills']=sum(bool(pred[m][i]['intermediate'].get('filled',0)) for i in ix)
  report['groups'][group]=block
 for m in pred:
  if m in ['gold','closed']:continue
  block={}
  for hits in sorted(set(metric(m,i,'n_hits') for i in ids)):
   ix=[i for i in ids if metric(m,i,'n_hits')==hits]
   v={n:avg(n,ix) for n in [m,'gold','closed','all'] if n in pred}
   block[str(hits)]=dict(n=len(ix),f1=v,types=dict(collections.Counter(qs[i]['kind'] for i in ix)),
     contribution=sum(metric('gold',i)-metric(m,i) for i in ix)/len(ids) if 'gold' in pred else None)
  report['decomposition'][m]=block
 if split=='pilot':
  def example(i):
   q=qs[i]
   return dict(id=i,question=q['question'],kind=q['kind'],titles=[x[0] for x in q['docs']],gold=q['answers'],support=q['support'],
    predictions={m:[p[i]['presented'],p[i]['pred'],p[i]['metrics']['f1']] for m,p in pred.items()})
  report['contrasts']={}
  for old,new in [('bm25','gold'),('set','gold'),('all','gold'),('bm25','set'),('set','all'),('bm25','bm25_4'),('closed','bm25'),('closed','set'),('list','set')]:
   for sign,tag in [(1,'gains'),(-1,'losses')]:
    ix=[i for i in ids if (metric(new,i)-metric(old,i))*sign>1e-9];label=old+'_'+new+'_'+tag
    report['contrasts'][label]=dict(n=len(ix),net=sum(metric(new,i)-metric(old,i) for i in ix)/len(ids),
     full_flip=sum(abs(metric(new,i)-metric(old,i))==1 for i in ix),ids=ix)
    report['cases'][label]=[example(i) for i in ix[:4]]
  for label,ix in {
    'gold_f1_zero':[i for i in ids if not metric('gold',i)],
    'set_misses':[i for i in ids if not metric('set',i,'complete')],
    'both_miss':[i for i in ids if not metric('set',i,'complete') and not metric('list',i,'complete')],
    'bm_one_hit':[i for i in ids if metric('bm25',i,'n_hits')==1],
    'lost_despite_all':[i for i in ids if metric('gold',i)==1 and metric('all',i)==0],
   }.items():
    report['contrasts'][label]=dict(n=len(ix),ids=ix,types=dict(collections.Counter(qs[i]['kind'] for i in ix)))
    report['cases'][label]=[example(i) for i in ix]
  path=root/'05_Experiments/pilot'
  (path/'examples.json').write_text(json.dumps(report.pop('cases'),ensure_ascii=False,indent=1),'utf8')
 (root/f'06_Results/metrics/{split}_diagnostics.json').write_text(json.dumps(report,indent=2),'utf8')
 print(json.dumps(report['groups']['all_questions'],indent=1))
if __name__=='__main__':analyze(sys.argv[1])
