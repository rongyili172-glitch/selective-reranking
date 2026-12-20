"""Offline regression tests. No model requests, account access or changes to the source data."""
import sys,json,unittest,tempfile,hashlib,itertools,math
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'03_Code'));sys.path.insert(0,str(root/'03_Code/evaluation'))
sys.path.insert(0,str(root/'03_Code/scripts'))
from expand_wiki import inherit
from run import Pool,readjson,select,seen,answer_prompt,dumps
from baselines.model import parse_order
from proposed_method.features import title_base,features,matrix,NAMES
from proposed_method.select import representation,load_weights
from evaluation.scoring import scores
from evaluation.official import reference
from summarize import holm,ci,mcnemar,swap_p
from reliability import diagnostics
from scale import fit_scale
from visibility import visible
from cluster import cluster_ci
from controls import route_tie
from learned_controls import local,logistic
from discounts import tails
from scripts.lock import digest
from oracle_pairs import questions as annotated_pairs, evaluate as answer_pair, contains_answer
class Dummy:
 def __init__(self,text):self.text=text;self.calls=[]
 def ask(self,prompt,cap):
  self.calls.append(prompt);return {'raw':self.text}
def record(split):return next(iter(readjson(root/f'04_Data/{split}.jsonl')))
class Selection(unittest.TestCase):
 def test_role_control(self):
  q,pool,chain,j,k=next(annotated_pairs())
  reader=Dummy('irrelevant')
  for j,k in itertools.combinations(range(1,len(chain)+1),2):
   row=answer_pair(reader,q,pool,chain,j,k)
   self.assertEqual(row['metrics']['n_hits'],2)
   self.assertEqual(row['metrics']['recall'],2/len(chain))
   displayed=[i for i in pool.order if i in (chain[j-1],chain[k-1])]
   self.assertEqual(reader.calls[-1],answer_prompt(pool,displayed))
   self.assertEqual(row['includes_last'],chain[-1] in displayed)
   pos=row['terminal_position']
   if pos:self.assertEqual(displayed[pos-1],chain[-1])
   else:self.assertNotIn(chain[-1],displayed)
 def test_answer_fields(self):
  q=dict(answers=['The River Dee','Dee River','a'],docs=[
   ['River','Dee is here'],['Street','The River Dee.'],['Dee River',''],
   ['River','River Deeds'],['Other','One by one']])
  self.assertEqual([contains_answer(q,i) for i in range(5)],[False,True,True,False,False])
 def test_locks(self):
  plan=json.loads((root/'08_Logs/method_lock.json').read_text('utf8'))
  for k,v in plan['hashes'].items():self.assertEqual(digest(root/k),v)
 def test_pools(self):
  for s,n in {'fit':15161,'pilot':200,'check':300,'hotpot':7405,'musique':2417,'twowiki':2000,'twowiki_all':12576}.items():
   ids=set()
   for q in readjson(root/f'04_Data/{s}.jsonl'):
    self.assertGreaterEqual(len(q['docs']),2)
    self.assertTrue(q['answers'])
    self.assertEqual(sorted(q['docs'][j][0] for j in q['support']),q['gold_titles'])
    self.assertTrue(q['id'] not in ids);ids.add(q['id'])
   self.assertEqual(len(ids),n)
 def test_stripping(self):
  self.assertEqual(title_base('Phoenix (band)'),['phoenix'])
  self.assertEqual(title_base('The (Early) Years'),['the','early','years'])
  self.assertEqual(title_base(''),[])
 def test_features_and_discounts(self):
  d=[['P','Q is linked to R.'],['Q (1)','R appears here'],['Q (2)','other'],['R','other']]
  p=Pool('What is P?',d)
  pairs,x=representation(p)
  self.assertEqual(x.shape,(6,len(NAMES)))
  a=x[pairs.index((0,1))]
  self.assertAlmostEqual(a[16],1/math.sqrt(1*3*2))
  self.assertEqual(a[17],a[16])
  self.assertEqual(x[pairs.index((1,2)),21],1)
  self.assertEqual(x[pairs.index((1,2)),14],0)
  np.testing.assert_allclose(tails(p,pairs,x)['both'],x[:,16:])
 def test_single_pair(self):
  q=record('pilot');q['docs']=q['docs'][:2]
  p=Pool(q['question'],q['docs'])
  sel,t,c=select('switch_80',2,q,p,None)
  self.assertEqual(sel,[0,1]);self.assertEqual(t['confidence'],1.);self.assertFalse(c)
 def test_parser(self):
  order=[5,0,3,2,1,4]
  self.assertEqual(parse_order('[3] > [3] > [0] > [8] > [2]',order,2),([3,0],2))
  self.assertEqual(parse_order('3 5',order,2),([3,1],2))
  self.assertEqual(parse_order('No results',order,2),([5,0],0))
  self.assertEqual(parse_order('[4]',order,2),([2,5],1))
 def test_no_gold(self):
  original=record('pilot')
  clean={k:original[k] for k in ['docs','question']}
  for m in ['full','point','edge','plain','walk','mmr','tfidf','bm25','rrf','switch_80','adaptive','set','list','tree_pair']:
   a=select(m,2,original,Pool(original['question'],original['docs']),Dummy('[3] [1]'))
   b=select(m,2,clean,Pool(clean['question'],clean['docs']),Dummy('[3] [1]'))
   self.assertEqual(a,b)
 def test_total_ties(self):
  docs=[['One','none'],['Two','none'],['Three','none'],['Four','none']]
  expected=None
  for ds in itertools.permutations(docs):
   p=Pool('Z',list(ds));chosen,t,_=select('full',2,{},p,None)
   answer=sorted(ds[j][0] for j in chosen)
   if expected is None:expected=answer
   self.assertEqual(answer,expected);self.assertAlmostEqual(t['confidence'],1/6)
 def test_policy(self):
  coverage=set()
  for q in itertools.islice(readjson(root/'04_Data/pilot.jsonl'),30):
   p=Pool(q['question'],q['docs']);a,t,_=select('full',2,q,p,None)
   reader=Dummy('[3] [1]');b,s,calls=select('switch_80',2,q,p,reader)
   routed=t['confidence']<.8;coverage.add(routed)
   self.assertEqual(bool(calls),routed);self.assertEqual(bool(reader.calls),routed)
   self.assertEqual(b,parse_order('[3] [1]',p.order,2)[0] if routed else a)
  self.assertEqual(coverage,{True,False})
 def test_same_request(self):
  q=record('check');p=Pool(q['question'],q['docs'])
  prompts=[answer_prompt(p,[i for i in p.order if i in z]) for z in [[2,5],[5,2]]]
  self.assertEqual(*prompts)
 def test_recovery(self):
  with tempfile.TemporaryDirectory() as path:
   p=Path(path)/'a.jsonl';p.write_bytes(b'{"id":"1"}\n{"id":')
   self.assertEqual(seen(p),{'1':{'id':'1'}});self.assertEqual(p.read_bytes(),b'{"id":"1"}\n')
   self.assertEqual(p.with_suffix('.incomplete').read_bytes(),b'{"id":')
class Evaluation(unittest.TestCase):
 def test_new_split_inherits_verified_prefix(self):
  with tempfile.TemporaryDirectory() as d:
   base=root/'06_Results/raw_predictions/pilot'
   temp=Path(d)
   methods=['set','full','switch_80']
   initial=inherit(base,temp,methods,200)
   self.assertGreater(initial['inherited_requests'],0)
   self.assertEqual(initial,inherit(base,temp,methods,200))
   for m in methods:
    self.assertEqual(digest(base/(m+'.jsonl')),digest(temp/(m+'.jsonl')))
   with (temp/'set.jsonl').open('r+b') as f:
    f.write(b' ')
   with self.assertRaises(AssertionError):inherit(base,temp,methods,200)
 def test_scale_closed_form(self):
  # For four binary choices at unit margin and a 3/4 success rate,
  # the optimal inverse temperature is log(3). A singleton adds no loss.
  x=fit_scale([[2,1],[1,2],[3,2],[1,0],[0]],[0,1,0,1,0])
  self.assertAlmostEqual(x['beta'],math.log(3),places=6)
  self.assertLess(x['nll_scaled'],x['nll_raw'])
 def test_observed_and_reference_titles(self):
  q={'question':'Who appeared in the series?','docs':[['The series','With Faisal and Anna.'],['Faysal (actor)','Cast.'],['Anna','Cast.']]}
  self.assertEqual(visible(q,[0,1]),0)
  self.assertEqual(visible(q,[0,2]),1)
  self.assertEqual(visible(q,[2,0]),1)
  q['question']='Who appeared in the series with Faysal?'
  self.assertEqual(visible(q,[0,1]),1)
 def test_group_resampling(self):
  a=cluster_ci([1,0,-1],['x','x','x'],'one_group',200)
  np.testing.assert_allclose(a,[0,0])
  b=cluster_ci([1,1,-1],['x','x','y'],'two_groups',1000)
  np.testing.assert_allclose(b,[-1,1])
 def test_diagnostics(self):
  good=diagnostics([1,0,0,1],[1,0,0,1])
  self.assertEqual(good['brier'],0);self.assertEqual(good['ece10'],0);self.assertEqual(good['auc'],1)
  tied=diagnostics([.5,.5],[1,0])
  self.assertEqual(tied['auc'],.5);self.assertEqual(tied['brier'],.25);self.assertEqual(tied['ece10'],0.)
  self.assertIsNone(diagnostics([.3,.8],[0,0])['auc'])
 def test_training_only_gate(self):
  x=np.array([[0.,1],[0.,1],[1.,1],[1.,1]])
  p,_=logistic(x,np.array([0.,0.,1.,1.]),x)
  self.assertLess(p[0],.5);self.assertGreater(p[2],.5)
  self.assertEqual(sorted('abc',key=route_tie),sorted('cba',key=route_tie))
 def test_local_signals(self):
  doc=[['One','A'],['Two','B'],['Three','C']]
  a=local(Pool('Nothing',doc));b=local(Pool('Nothing',doc[::-1]))
  np.testing.assert_allclose(a,b);self.assertEqual(len(a),6)
  self.assertTrue(np.isfinite(a).all());self.assertAlmostEqual(a[-1],math.log(3))
 def test_metrics(self):
  for s in ['hotpot','musique','twowiki']:
   ref=reference(s)
   for pred,gold in [('a cat.',['cat']),('China',['the US','China']),('Yes indeed.',['yes']),('',['']),('No.',['yes']),('a',['the']),('the the red red',['red blue']),('13',['13th'])]:
    q=dict(corpus=s,support=[3,4,5],answers=gold)
    x=scores(q,[3,5],pred);em,f1=ref(pred,gold)
    self.assertEqual(x['em'],em);self.assertAlmostEqual(x['f1'],f1)
    self.assertEqual(x['complete'],0);self.assertAlmostEqual(x['recall'],2/3)
 def test_statistics(self):
  self.assertEqual(holm([.03,.01]),[.03,.02])
  self.assertEqual(ci(np.ones(20),'ones'),[1.,1.])
  self.assertAlmostEqual(mcnemar(np.array([1,1,1,1,0])),.125)
  self.assertEqual(mcnemar(np.zeros(5)),1)
  self.assertEqual(swap_p(np.array([1.,-1.,0]),'test'),1.)
  self.assertAlmostEqual(swap_p(np.array([1.,1.,1.,1.]),'test'),.125,delta=.008)
if __name__=='__main__':unittest.main()
