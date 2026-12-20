"""Development splits for transfer. Follow original answer-alias and passage conventions."""
from prepare import base,data,save,digest,norm
import json,zipfile,sys,itertools,collections
src=data/'source'
def musique():
 with (src/'musique_dev.jsonl').open(encoding='utf8') as f:
  for r in map(json.loads,f):
   assert r['answerable'] and [p['idx'] for p in r['paragraphs']]==list(range(len(r['paragraphs'])))
   docs=[[p['title'],p['paragraph_text']] for p in r['paragraphs']]
   support=[p['idx'] for p in r['paragraphs'] if p['is_supporting']]
   answers=list(dict.fromkeys([r['answer']]+r['answer_aliases']))
   yield dict(corpus='musique',id=r['id'],question=r['question'],kind=r['id'].split('__')[0],docs=docs,
        answers=answers,support=support,gold_titles=sorted(docs[i][0] for i in support))
def twowiki():
 with zipfile.ZipFile(src/'2wiki.zip') as z:
  with z.open('data_ids/dev.json') as f:dev=json.load(f)
  wanted={r['answer_id'] for r in dev if r['answer_id']}
  with z.open('data_ids/id_aliases.json') as f:
   aliases={d['Q_id']:set(d['aliases']+d['demonyms']) for d in map(json.loads,f) if d['Q_id'] in wanted}
  print('alias dictionary',len(aliases),'of',len(wanted))
 for r in sorted(dev,key=lambda r:digest(r['_id'])):
  docs=[[t,' '.join(s.strip() for s in ss if s.strip())] for t,ss in r['context']]
  titles=sorted({p[0] for p in r['supporting_facts']})
  support=[i for i,(t,_) in enumerate(docs) if t in titles]
  assert sorted(docs[i][0] for i in support)==titles
  answers=[r['answer']]+sorted(aliases.get(r['answer_id'],set())-{r['answer']})
  yield dict(corpus='twowiki',id=r['_id'],question=r['question'],kind=r['type'],docs=docs,
             answers=answers,support=support,gold_titles=titles)
def overlap():
 sets={};report={}
 for name in ['pilot','check','fit','hotpot','musique','twowiki','twowiki_all']:
  with (data/f'{name}.jsonl').open(encoding='utf8') as f:
   rows=[(r['id'],norm(r['question']),len(r['answers']),len(r['docs']),len(r['support'])) for r in map(json.loads,f)]
  sets[name]={i:q for i,q,*_ in rows}
  block=dict(n=len(rows),distinct_q=len(set(sets[name].values())),aliases=sum(a>1 for _,_,a,_,_ in rows),
      candidates=dict(collections.Counter(k for _,_,_,k,_ in rows)),support=dict(collections.Counter(n for *_,n in rows)))
  report[name]=block
  training={i:q for key in ['pilot','check','fit'] if key in sets and key!=name for i,q in sets[key].items()}
  texts=set(training.values())
  block['same_id_as_train']=sorted(set(sets[name])&set(training))
  block['same_normalized_question_as_train']=[i for i,q in sets[name].items() if q in texts]
  print(name,block['n'],block['distinct_q'],block['aliases'],len(block['same_id_as_train']),len(block['same_normalized_question_as_train']))
 assert set(sets['twowiki'])<=set(sets['twowiki_all'])
 report['across_dev']={a+'_'+b:len(set(sets[a].values())&set(sets[b].values())) for a,b in itertools.combinations(['hotpot','musique','twowiki'],2)}
 (base/'08_Logs/split_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
if __name__=='__main__':
 assert (base/'08_Logs/method_lock.json').exists()
 assert len(save('musique',musique()))==2417
 assert len(save('twowiki_all',twowiki()))==12576
 with (data/'twowiki_all.jsonl').open(encoding='utf8') as src_all:
  assert len(save('twowiki',itertools.islice(map(json.loads,src_all),2000)))==2000
 overlap()
