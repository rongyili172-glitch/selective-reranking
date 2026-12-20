"""Load the archived reference answer metrics unchanged. No joint sentence-level claims."""
import sys,types,importlib.util,hashlib,json
from pathlib import Path
source=Path(__file__).resolve().parents[2]/'04_Data'/'source'
def module(name,filename):
 path=source/filename
 meta=json.loads(source.joinpath(filename+'.meta.json').read_text('utf8'))
 assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['sha256']
 spec=importlib.util.spec_from_file_location(name,path)
 obj=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(obj)
 return obj
def reference(split):
 if split=='musique':
  parent=types.ModuleType('metrics')
  prev={k:sys.modules.get(k) for k in ['metrics','metrics.metric']}
  try:
   sys.modules['metrics']=parent
   sys.modules['metrics.metric']=module('metrics.metric','musique_metric.py')
   orig=module('musique_ref','musique_answer.py')
  finally:
   for k,v in prev.items():
    if v is None:sys.modules.pop(k,None)
    else:sys.modules[k]=v
  def evaluate(pred,answers):
   metric=orig.AnswerMetric()
   metric(pred,answers)
   return metric.get_metric()
  return evaluate
 if split.startswith('twowiki'):
  orig=module('wiki_ref','2wikimultihop_evaluate_v1.1.py')
  def evaluate(pred,answers):
   d=dict(em=0,f1=0,prec=0,recall=0)
   orig.update_answer(d,pred,answers)
   return d['em'],d['f1']
  return evaluate
 orig=module('hotpot_ref','hotpot_evaluate_v1.py')
 return lambda p,a:(max(orig.exact_match_score(p,g) for g in a),max(orig.f1_score(p,g)[0] for g in a))
